#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V24.0 模块化工程一键打包与静态门禁脚本
====================================
用法:
  python3 sim-portfolio/qmt/v24_modular/build_bundle.py          # 打包并执行 5 道内建门禁
  python3 sim-portfolio/qmt/v24_modular/build_bundle.py --copy   # 打包 + 5 门禁 + 写入 macOS 剪贴板并 pbpaste 回验
"""

import ast
import glob
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import time

MODULAR_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(MODULAR_DIR, "src")
DIST_DIR = os.path.join(MODULAR_DIR, "dist")
DIST_PATH = os.path.join(DIST_DIR, "v24_bigqmt_bundled_executor.py")

ALLOWED_IMPORTS = {"datetime", "math"}
QMT_BUILTIN_NAMES = {"get_trade_detail_data", "passorder", "cancel", "ContextInfo"}
FORBIDDEN_CHARS = ("~", "\uff5e", "\u2014", "\u2013")
FORBIDDEN_IO_NAMES = {"open", "requests", "urllib", "urllib2", "urllib3", "httpx", "aiohttp", "socket", "yfinance"}
HEADER_MARKER = "# === MODULE_HEADER_END ==="


def _strip_module_body(raw_text, is_first):
    """剥离模块头部编码声明/模块标记与顶层 import, 返回 (doc_block, imports, body_lines)"""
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
            if s in ("from datetime import datetime", "import math"):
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
    """验证 01..06 模块严格单向 DAG (低编号模块绝不调用高编号模块函数)"""
    mod_defs = {}
    all_defs = {}
    for idx, (fname, src) in enumerate(mod_sources):
        tree = ast.parse(src, filename=fname)
        names = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                names.add(node.name)
                all_defs[node.name] = idx
        mod_defs[idx] = names

    violations = []
    for idx, (fname, src) in enumerate(mod_sources):
        tree = ast.parse(src, filename=fname)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                        callee = sub.func.id
                        def_idx = all_defs.get(callee)
                        if def_idx is not None and def_idx > idx:
                            violations.append("{0}:{1}() -> {2}() (defined in module {3})".format(
                                fname, node.name, callee, mod_sources[def_idx][0]))
    if violations:
        raise AssertionError("DAG circular/upward dependency detected:\n  " + "\n  ".join(violations))


def build_bundle():
    t0 = time.time()
    mod_paths = sorted(glob.glob(os.path.join(SRC_DIR, "[0-9][0-9]_*.py")))
    if len(mod_paths) != 6:
        raise RuntimeError("Expected 6 modules in {0}, got {1}: {2}".format(SRC_DIR, len(mod_paths), mod_paths))

    mod_sources = []
    mod_stats = []
    parsed_mods = []
    merged_imports = []
    seen_imports = set()

    for i, path in enumerate(mod_paths):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
        mod_sources.append((fname, raw))
        mod_stats.append((fname, len(raw.splitlines())))
        doc_lines, imports, body_lines = _strip_module_body(raw, is_first=(i == 0))
        parsed_mods.append((fname, doc_lines, body_lines))
        for imp in imports:
            if imp not in seen_imports:
                seen_imports.add(imp)
                merged_imports.append(imp)

    bundle_parts = ["#encoding:gbk"]
    for i, (fname, doc_lines, body_lines) in enumerate(parsed_mods):
        if i == 0:
            bundle_parts.extend(doc_lines)
            for imp in merged_imports:
                bundle_parts.append(imp)
            bundle_parts.append("")
        else:
            bundle_parts.append("")
            bundle_parts.append("")
            bundle_parts.append("# --- [{0}] ---".format(fname))
        bundle_parts.extend(body_lines)

    bundle_src = "\n".join(bundle_parts) + "\n"
    _verify_module_dag(mod_sources)

    os.makedirs(DIST_DIR, exist_ok=True)
    raw_bytes = bundle_src.encode("gbk")
    with open(DIST_PATH, "wb") as f:
        f.write(raw_bytes)

    elapsed_ms = (time.time() - t0) * 1000.0
    return raw_bytes, bundle_src, mod_stats, elapsed_ms


def run_builtin_gates(raw_bytes, bundle_src):
    # Gate 1: GBK byte round-trip + header + forbidden chars
    lines = raw_bytes.splitlines()
    assert lines[0].decode("ascii") == "#encoding:gbk", "Line 1 must be #encoding:gbk"
    decoded = raw_bytes.decode("gbk")
    assert decoded.encode("gbk") == raw_bytes, "GBK round-trip mismatch"
    for ch in FORBIDDEN_CHARS:
        assert ch not in decoded, "Forbidden char found: " + repr(ch)
    assert "_v23_state" not in decoded, "_v23_state forbidden residue found"
    g1 = "PASS (GBK round-trip {0} bytes, {1} lines, 0 forbidden chars)".format(len(raw_bytes), len(lines))

    # Gate 2: Python 3.6.8 AST + zero builtin round()
    tree = ast.parse(raw_bytes, filename=DIST_PATH)
    for node in ast.walk(tree):
        assert not isinstance(node, ast.JoinedStr), "f-string forbidden in Py3.6.8"
        if hasattr(ast, "NamedExpr"):
            assert not isinstance(node, ast.NamedExpr), "walrus operator := forbidden in Py3.6.8"
        if hasattr(ast, "AnnAssign"):
            assert not isinstance(node, ast.AnnAssign), "type-annotated assign forbidden in Py3.6.8"
        if isinstance(node, ast.FunctionDef):
            assert node.returns is None, "return annotation forbidden in Py3.6.8: " + node.name
            for arg in list(node.args.args) + list(node.args.kwonlyargs):
                assert arg.annotation is None, "arg annotation forbidden in Py3.6.8: " + arg.arg
    for idx, ln in enumerate(decoded.splitlines(), 1):
        assert not ("round(" in ln and "_round2(" not in ln), "Builtin round() found on line {0}".format(idx)
        if re.search(r"\bround\(", ln):
            raise AssertionError("Builtin round() call on line {0}".format(idx))
    g2 = "PASS (Py3.6.8 AST clean: 0 f-string/walrus/annotations/builtin round())"

    # Gate 3: Import whitelist & zero disk IO / network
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
            assert node.func.id not in FORBIDDEN_IO_NAMES, "Forbidden IO/net call: " + node.func.id
        elif isinstance(node, ast.Name):
            assert node.id not in (FORBIDDEN_IO_NAMES - {"open"}), "Forbidden net symbol: " + node.id
    g3 = "PASS (Imports={0}, zero disk IO / zero network)".format(sorted(found_imports))

    # Gate 4: Default config safety lock
    ns = {
        "get_trade_detail_data": lambda *a, **k: [],
        "passorder": lambda *a, **k: None,
        "cancel": lambda *a, **k: True,
    }
    exec(compile(raw_bytes, DIST_PATH, "exec"), ns)
    assert ns.get("DRY_RUN") is True, "Default DRY_RUN MUST be True!"
    assert ns.get("BUY_MODE") == "NONE", "Default BUY_MODE MUST be NONE!"
    assert ns.get("BUY_CODE") == "", "Default BUY_CODE MUST be empty!"
    assert ns.get("SELL_CODE") == "", "Default SELL_CODE MUST be empty!"
    assert ns.get("BUY_BASKET") == [], "Default BUY_BASKET MUST be []!"
    assert ns.get("SELL_BASKET") == [], "Default SELL_BASKET MUST be []!"
    assert ns.get("ACCOUNT_ID") == "18890995", "Default ACCOUNT_ID mismatch!"
    g4 = "PASS (DRY_RUN=True, BUY_MODE=NONE, empty targets, ACCOUNT_ID=18890995)"

    # Gate 5: py_compile + ruff (0 non-QMT warnings)
    with tempfile.TemporaryDirectory() as tmpd:
        cfile = os.path.join(tmpd, "v24_check.pyc")
        py_compile.compile(DIST_PATH, cfile=cfile, doraise=True)

    p = subprocess.run(
        ["ruff", "check", "--select", "E,F,W", "--ignore", "E501", "--output-format", "json",
         "--stdin-filename", "v24_bigqmt_bundled_executor.py", "-"],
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
    g5 = "PASS (py_compile OK; ruff 0 non-QMT warnings, {0} expected QMT-runtime F821)".format(qmt_cnt)

    return [
        ("Gate 1 [GBK Round-Trip]", g1),
        ("Gate 2 [Py3.6.8 AST]", g2),
        ("Gate 3 [Import & IO]", g3),
        ("Gate 4 [Safety Locks]", g4),
        ("Gate 5 [Compile & Ruff]", g5),
    ]


def copy_to_clipboard(bundle_src):
    env = dict(os.environ, LANG="en_US.UTF-8", LC_ALL="en_US.UTF-8")
    subprocess.run(["pbcopy"], input=bundle_src.encode("utf-8"), check=True, env=env)
    got = subprocess.run(["pbpaste"], capture_output=True, check=True, env=env).stdout.decode("utf-8")
    assert got == bundle_src, "pbpaste verification failed! Clipboard mismatch ({0} vs {1} chars)".format(
        len(got), len(bundle_src))
    return len(got)


def main():
    do_copy = ("--copy" in sys.argv)
    raw_bytes, bundle_src, mod_stats, elapsed_ms = build_bundle()
    gates = run_builtin_gates(raw_bytes, bundle_src)

    total_lines = len(bundle_src.splitlines())
    print("=== V24 MODULAR BUILD SUMMARY ===")
    print("Output: {0}".format(DIST_PATH))
    print("Build Time: {0:.1f} ms | Total Lines: {1} | Size: {2} bytes".format(elapsed_ms, total_lines, len(raw_bytes)))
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
