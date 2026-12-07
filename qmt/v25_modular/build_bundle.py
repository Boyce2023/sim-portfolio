#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S4.0 (V25) 模块化工程一键打包与静态门禁脚本
====================================
用法:
  python3 sim-portfolio/qmt/v25_modular/build_bundle.py                   # 打包到 v25_modular/dist/s4_bigqmt_autojson_executor.py (同步 v25 兼容名) 并执行 5 道内建门禁
  python3 sim-portfolio/qmt/v25_modular/build_bundle.py --sync-legacy-dist # 同步写入 v24_modular/dist/v25_bigqmt_autojson_executor.py
  python3 sim-portfolio/qmt/v25_modular/build_bundle.py --copy             # 打包 + 5 门禁 + 写入 macOS 剪贴板并 pbpaste 回验
"""

import ast
import hashlib
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import time

MODULAR_DIR = os.path.dirname(os.path.abspath(__file__))
QMT_DIR = os.path.dirname(MODULAR_DIR)
SRC_DIR = os.path.join(MODULAR_DIR, "src")
DIST_DIR = os.path.join(MODULAR_DIR, "dist")
DIST_FILENAME = "s4_bigqmt_autojson_executor.py"
COMPAT_DIST_FILENAME = "v25_bigqmt_autojson_executor.py"
DIST_PATH = os.path.join(DIST_DIR, DIST_FILENAME)
COMPAT_DIST_PATH = os.path.join(DIST_DIR, COMPAT_DIST_FILENAME)
LEGACY_V25_DIST_PATH = os.path.join(QMT_DIR, "v24_modular", "dist", COMPAT_DIST_FILENAME)
V24_FROZEN_DIST_PATH = os.path.join(QMT_DIR, "v24_modular", "dist", "v24_bigqmt_bundled_executor.py")
EXPECTED_V24_SHA256 = "e845df6d3e38d8208e28e5645e59ec9b9c78d7fd807e51b0375b33a77ca0f229"

MODULE_ORDER = (
    "01_config_and_state.py",
    "01b_v25_autojson.py",
    "02_broker_and_clock.py",
    "03_ledger_and_reconcile.py",
    "04_sell_guard.py",
    "05_buy_engine.py",
    "06_callbacks_and_main.py",
)

CANONICAL_IMPORT_ORDER = (
    "from datetime import datetime",
    "import json",
    "import math",
    "import os",
)

ALLOWED_IMPORTS = {"datetime", "json", "math", "os"}
QMT_BUILTIN_NAMES = {"get_trade_detail_data", "passorder", "cancel", "ContextInfo"}
FORBIDDEN_CHARS = ("~", "\uff5e", "\u2014", "\u2013")
FORBIDDEN_NET_EXEC_NAMES = {
    "requests", "urllib", "urllib2", "urllib3", "httpx", "aiohttp",
    "socket", "yfinance", "eval", "exec", "__import__", "subprocess",
}
HEADER_MARKER = "# === MODULE_HEADER_END ==="
# 01b 仅在运行期调用 02 中的日志工具, 其本身严格位于 01 之后且由 init/on_timer 触发
ALLOWED_DEFERRED_REFS = {
    ("01b_v25_autojson.py", "02_broker_and_clock.py", "_now_str"),
    ("01b_v25_autojson.py", "02_broker_and_clock.py", "_log"),
}


def _strip_module_body(raw_text, is_first):
    """剥离模块头部编码声明/模块标记与顶层 import, 返回 (doc_lines, imports, body_lines)"""
    assert "\r" not in raw_text, "CRLF/CR found in module source; only LF is allowed"
    lines = raw_text.splitlines()
    if HEADER_MARKER in lines:
        idx = lines.index(HEADER_MARKER)
        head_lines = lines[:idx]
        tail_lines = lines[idx + 1:]
    else:
        head_lines = []
        tail_lines = lines

    doc_lines = []
    if is_first:
        for ln in head_lines:
            s = ln.strip()
            if s.startswith("# -*- coding:") or s.startswith("#encoding:") or s.startswith("# encoding:"):
                continue
            doc_lines.append(ln)

    imports = []
    body_lines = []
    in_top_imports = True
    for ln in tail_lines:
        s = ln.strip()
        if in_top_imports:
            if not s:
                continue
            if s in CANONICAL_IMPORT_ORDER:
                imports.append(s)
                continue
            in_top_imports = False
        body_lines.append(ln)

    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    while body_lines and not body_lines[-1].strip():
        body_lines.pop()

    return doc_lines, imports, body_lines


def _verify_module_dag(mod_sources):
    """验证 7 模块严格单向 DAG (仅允许显式登记的 01b->02 运行期日志延迟引用)"""
    all_defs = {}
    for idx, (fname, src) in enumerate(mod_sources):
        tree = ast.parse(src, filename=fname)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                all_defs[node.name] = idx
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        all_defs[tgt.id] = idx

    violations = []
    for idx, (fname, src) in enumerate(mod_sources):
        tree = ast.parse(src, filename=fname)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        def_idx = all_defs.get(sub.id)
                        if def_idx is not None and def_idx > idx:
                            target_mod = mod_sources[def_idx][0]
                            if (fname, target_mod, sub.id) not in ALLOWED_DEFERRED_REFS:
                                violations.append("{0}:{1}() -> {2} (defined in {3})".format(
                                    fname, node.name, sub.id, target_mod))
    if violations:
        raise AssertionError("DAG circular/upward dependency detected:\n  " + "\n  ".join(violations))


def _assert_py368_ast_and_no_round(tree, decoded_text, label):
    """校验 Python 3.6.8 AST 纯洁度与零内置 round()"""
    for node in ast.walk(tree):
        assert not isinstance(node, ast.JoinedStr), "{0}: f-string forbidden in Py3.6.8".format(label)
        if hasattr(ast, "NamedExpr"):
            assert not isinstance(node, ast.NamedExpr), "{0}: walrus := forbidden in Py3.6.8".format(label)
        if hasattr(ast, "AnnAssign"):
            assert not isinstance(node, ast.AnnAssign), "{0}: type-annotated assign forbidden in Py3.6.8".format(label)
        if isinstance(node, ast.FunctionDef):
            assert node.returns is None, "{0}: return annotation forbidden: {1}".format(label, node.name)
            for arg in list(node.args.args) + list(node.args.kwonlyargs):
                assert arg.annotation is None, "{0}: arg annotation forbidden: {1}".format(label, arg.arg)
    for idx, ln in enumerate(decoded_text.splitlines(), 1):
        assert not ("round(" in ln and "_round2(" not in ln), "{0}: Builtin round() on line {1}".format(label, idx)
        if re.search(r"\bround\(", ln):
            raise AssertionError("{0}: Builtin round() call on line {1}".format(label, idx))


def assemble_bundle_bytes():
    """确定性读取 src/*.py, 校验 DAG 并组装精确 GBK+LF 字节流 (不写磁盘)"""
    found_mods = sorted(
        f for f in os.listdir(SRC_DIR)
        if f.endswith(".py") and re.match(r"^[0-9][0-9]", f)
    )
    if tuple(found_mods) != tuple(sorted(MODULE_ORDER)):
        raise RuntimeError(
            "Module set mismatch in {0}: found={1}, expected={2}".format(
                SRC_DIR, found_mods, sorted(MODULE_ORDER)
            )
        )

    mod_sources = []
    mod_stats = []
    parsed_mods = []
    seen_imports = set()

    for i, fname in enumerate(MODULE_ORDER):
        path = os.path.join(SRC_DIR, fname)
        with open(path, "r", encoding="utf-8", newline="") as f:
            raw = f.read()
        mod_tree = ast.parse(raw, filename=path)
        _assert_py368_ast_and_no_round(mod_tree, raw, fname)
        mod_sources.append((fname, raw))
        mod_stats.append((fname, len(raw.splitlines())))
        doc_lines, imports, body_lines = _strip_module_body(raw, is_first=(i == 0))
        parsed_mods.append((fname, doc_lines, body_lines))
        seen_imports.update(imports)

    merged_imports = [imp for imp in CANONICAL_IMPORT_ORDER if imp in seen_imports]

    bundle_parts = ["#encoding:gbk"]
    for i, (fname, doc_lines, body_lines) in enumerate(parsed_mods):
        if i == 0:
            bundle_parts.extend(doc_lines)
            bundle_parts.extend(merged_imports)
            bundle_parts.append("")
        else:
            bundle_parts.append("")
            bundle_parts.append("# --- [{0}] ---".format(fname))
        bundle_parts.extend(body_lines)

    bundle_src = "\n".join(bundle_parts) + "\n"
    assert "\r" not in bundle_src, "CR character leaked into bundled source!"
    _verify_module_dag(mod_sources)
    raw_bytes = bundle_src.encode("gbk")
    return raw_bytes, bundle_src, mod_stats


def build_bundle(out_path=None, sync_legacy_dist=False):
    t0 = time.time()
    target_path = out_path or DIST_PATH
    raw_bytes, bundle_src, mod_stats = assemble_bundle_bytes()

    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    with open(target_path, "wb") as f:
        f.write(raw_bytes)

    if os.path.abspath(target_path) == os.path.abspath(DIST_PATH):
        with open(COMPAT_DIST_PATH, "wb") as f:
            f.write(raw_bytes)

    if sync_legacy_dist:
        os.makedirs(os.path.dirname(LEGACY_V25_DIST_PATH), exist_ok=True)
        with open(LEGACY_V25_DIST_PATH, "wb") as f:
            f.write(raw_bytes)

    elapsed_ms = (time.time() - t0) * 1000.0
    return raw_bytes, bundle_src, mod_stats, elapsed_ms


def run_builtin_gates(raw_bytes, bundle_src, target_path=None):
    check_path = target_path or DIST_PATH
    # Gate 1: GBK 字节级无损往返 + 首行编码 + 零 CRLF + 零禁用字符
    assert b"\r" not in raw_bytes, "CR/CRLF found in bundled bytes"
    assert raw_bytes.endswith(b"\n") and not raw_bytes.endswith(b"\n\n"), "Expected single trailing LF"
    lines = raw_bytes.splitlines()
    assert lines[0].decode("ascii") == "#encoding:gbk", "Line 1 must be #encoding:gbk"
    decoded = raw_bytes.decode("gbk")
    assert decoded.encode("gbk") == raw_bytes, "GBK round-trip mismatch"
    for ch in FORBIDDEN_CHARS:
        assert ch not in decoded, "Forbidden char found: " + repr(ch)
    assert "_v23_state" not in decoded, "_v23_state forbidden residue found"
    g1 = "PASS (GBK+LF round-trip {0} bytes, {1} lines, 0 forbidden chars)".format(len(raw_bytes), len(lines))

    # Gate 2: Python 3.6.8 AST + 零内置 round()
    tree = ast.parse(raw_bytes, filename=check_path)
    _assert_py368_ast_and_no_round(tree, decoded, DIST_FILENAME)
    g2 = "PASS (Py3.6.8 AST clean: 0 f-string/walrus/annotations/builtin round())"

    # Gate 3: Import 白名单 & 零外网/动态执行
    found_imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                found_imports.add(a.name)
                assert a.name in ALLOWED_IMPORTS, "Forbidden import: " + a.name
        elif isinstance(node, ast.ImportFrom):
            found_imports.add(node.module)
            assert node.module in ALLOWED_IMPORTS, "Forbidden import from: " + str(node.module)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in FORBIDDEN_NET_EXEC_NAMES, "Forbidden net/exec call: " + node.func.id
        elif isinstance(node, ast.Name):
            assert node.id not in FORBIDDEN_NET_EXEC_NAMES, "Forbidden net/exec symbol: " + node.id
    g3 = "PASS (Imports={0}, zero network/eval/yfinance)".format(sorted(found_imports))

    # Gate 4: 默认配置安全铁锁
    ns = {
        "get_trade_detail_data": lambda *a, **k: [],
        "passorder": lambda *a, **k: None,
        "cancel": lambda *a, **k: True,
    }
    exec(compile(raw_bytes, check_path, "exec"), ns)
    assert ns.get("DRY_RUN") is False, "S4.0 Live mode explicitly authorized by Buwen: DRY_RUN MUST be False!"
    assert ns.get("SYSTEM_VERSION") == "S4.0", "SYSTEM_VERSION MUST be 'S4.0'!"
    assert ns.get("AUTO_JSON_ENABLED") is False, "S4.0 Route-1 clipboard mode: AUTO_JSON_ENABLED MUST be False!"
    for rp_name in ("AUTO_JSON_PATH", "AUTO_JSON_STATE_PATH", "BRIDGE_DIR"):
        rp_val = str(ns.get(rp_name) or "")
        assert not rp_val.lower().startswith(("\\\\", "//", "\\tsclient")), "Forbidden UNC read/state path {0}: {1}".format(rp_name, rp_val)
    auto_p = str(ns.get("AUTO_JSON_PATH") or "")
    assert auto_p == r"C:\qmt_state\daily_order_signal.json", "Unexpected AUTO_JSON_PATH: " + auto_p
    mirror_p = str(ns.get("LOG_MIRROR_PATH") or "")
    assert mirror_p == r"\\tsclient\qmt_bridge\s4_live.log", "Unexpected LOG_MIRROR_PATH: " + mirror_p
    assert ns.get("LOG_MIRROR_FORCE_WRITE") is False, "Default LOG_MIRROR_FORCE_WRITE MUST be False!"
    assert ns.get("AUTO_JSON_MANUAL_OVERRIDE") is False
    assert ns.get("BUY_MODE") == "NONE"
    assert ns.get("BUY_CODE") == ""
    assert ns.get("SELL_CODE") == ""
    assert ns.get("BUY_BASKET") == []
    assert ns.get("SELL_BASKET") == []
    assert ns.get("ACCOUNT_ID") == "18890995"
    g4 = "PASS (DRY_RUN=False [S4.0 Live], AUTO_JSON_ENABLED=False [Route1], LOG_MIRROR_PATH=wb-only, BUY_MODE=NONE, ACCOUNT_ID=18890995)"

    # Gate 5: py_compile + ruff (0 non-QMT warnings) + V24 冻结校验
    with tempfile.TemporaryDirectory() as tmpd:
        cfile = os.path.join(tmpd, "v25_check.pyc")
        tmp_src = os.path.join(tmpd, DIST_FILENAME)
        with open(tmp_src, "wb") as tf:
            tf.write(raw_bytes)
        py_compile.compile(tmp_src, cfile=cfile, doraise=True)

    p = subprocess.run(
        ["ruff", "check", "--select", "E,F,W", "--ignore", "E501", "--output-format", "json",
         "--stdin-filename", DIST_FILENAME, "-"],
        input=bundle_src,
        text=True,
        capture_output=True,
    )
    if p.returncode not in (0, 1):
        raise RuntimeError("ruff execution failed: " + p.stderr)
    diags = json.loads(p.stdout or "[]")
    non_qmt = []
    qmt_cnt = 0
    for d in diags:
        code = d.get("code", "")
        msg = d.get("message", "")
        if code == "F821" and any("`{0}`".format(nm) in msg for nm in QMT_BUILTIN_NAMES):
            qmt_cnt += 1
            continue
        non_qmt.append("L{0}: {1} {2}".format(d.get("location", {}).get("row", "?"), code, msg))
    assert not non_qmt, "Non-QMT ruff warnings found:\n  " + "\n  ".join(non_qmt)
    if os.path.exists(V24_FROZEN_DIST_PATH):
        with open(V24_FROZEN_DIST_PATH, "rb") as vf:
            v24_sha = hashlib.sha256(vf.read()).hexdigest()
        assert v24_sha == EXPECTED_V24_SHA256, "V24 frozen executor modified! {0}".format(v24_sha)
    g5 = "PASS (py_compile OK; ruff 0 non-QMT warnings, {0} expected QMT F821; V24 untouched)".format(qmt_cnt)

    return [
        ("Gate 1 [GBK+LF Round-Trip]", g1),
        ("Gate 2 [Py3.6.8 AST]", g2),
        ("Gate 3 [Import & NetLock]", g3),
        ("Gate 4 [Safety Locks]", g4),
        ("Gate 5 [Compile/Ruff/V24]", g5),
    ]


def copy_to_clipboard(bundle_src):
    env = dict(os.environ, LANG="en_US.UTF-8", LC_ALL="en_US.UTF-8", __CF_USER_TEXT_ENCODING="0x1F5:0x08000100:0x08000100")
    subprocess.run(["pbcopy"], input=bundle_src.encode("utf-8"), check=True, env=env)
    got = subprocess.run(["pbpaste"], capture_output=True, check=True, env=env).stdout.decode("utf-8")
    assert got == bundle_src, "pbpaste verification failed ({0} vs {1} chars)".format(len(got), len(bundle_src))
    return len(got)


def main():
    do_copy = ("--copy" in sys.argv)
    sync_legacy = ("--sync-legacy-dist" in sys.argv)
    raw_bytes, bundle_src, mod_stats, elapsed_ms = build_bundle(sync_legacy_dist=sync_legacy)
    gates = run_builtin_gates(raw_bytes, bundle_src, target_path=DIST_PATH)
    dist_sha = hashlib.sha256(raw_bytes).hexdigest()

    total_lines = len(bundle_src.splitlines())
    print("=== S4.0 (V25) MODULAR BUILD SUMMARY ===")
    print("Output: {0}".format(DIST_PATH))
    print("Compat Sync: {0}".format(COMPAT_DIST_PATH))
    if sync_legacy:
        print("Legacy Sync: {0}".format(LEGACY_V25_DIST_PATH))
    print("Build Time: {0:.1f} ms | Total Lines: {1} | Size: {2} bytes".format(elapsed_ms, total_lines, len(raw_bytes)))
    print("SHA256: {0}".format(dist_sha))
    print("Modules:")
    for fname, nlines in mod_stats:
        print("  - {0}: {1} lines".format(fname, nlines))
    print("Gates:")
    for gname, gmsg in gates:
        print("  [PASS] {0}: {1}".format(gname, gmsg))
    if do_copy:
        copied_chars = copy_to_clipboard(bundle_src)
        print("  [PASS] Clipboard (--copy): Copied & pbpaste verified ({0} chars)".format(copied_chars))


if __name__ == "__main__":
    main()
