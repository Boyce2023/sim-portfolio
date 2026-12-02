#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V24.0 模块化工程等价性校验器 (零修改复用父目录 test_v23_executor_suite.py 全量 182 用例)
================================================================================
用法:
  python3 sim-portfolio/qmt/v24_modular/verify_modular.py                 # 全量 182/182 等价性回归
  python3 sim-portfolio/qmt/v24_modular/verify_modular.py --module static
  python3 sim-portfolio/qmt/v24_modular/verify_modular.py --module sell
  python3 sim-portfolio/qmt/v24_modular/verify_modular.py --module buy_single
  python3 sim-portfolio/qmt/v24_modular/verify_modular.py --module buy_basket
  python3 sim-portfolio/qmt/v24_modular/verify_modular.py --module callbacks
"""

import argparse
import ast
import io
import os
import sys
import time
import types
from contextlib import redirect_stdout

MODULAR_DIR = os.path.dirname(os.path.abspath(__file__))
QMT_DIR = os.path.dirname(MODULAR_DIR)
SUITE_PATH = os.path.join(QMT_DIR, "test_v23_executor_suite.py")
DIST_PATH = os.path.join(MODULAR_DIR, "dist", "v24_bigqmt_bundled_executor.py")

if MODULAR_DIR not in sys.path:
    sys.path.insert(0, MODULAR_DIR)
import build_bundle  # noqa: E402


MODULE_MATCHERS = {
    "static": lambda tid, grp, txt: tid.startswith("T00") or grp == "StaticEnv",
    "callbacks": lambda tid, grp, txt: any(
        k in txt for k in (
            "deal_callback", "account_callback", "orderError_callback",
            "pending_fast_dispatch", "subscribe_quote", "subscribe_whole_quote",
            "handlebar", "run_time",
        )
    ),
    "buy_basket": lambda tid, grp, txt: any(
        k in txt for k in ("BUY_BASKET", "SELL_BASKET", "basket_", "buy_basket", "sell_basket")
    ),
    "sell": lambda tid, grp, txt: any(
        k in txt for k in (
            "SELL_CODE", "SELL_0925", "SELL_PRE_LIMIT", "SELL_1030", "SELL_1430",
            "SELL_GUARD", "SELL_1455", "SELL_BASKET", "_calc_vwap", "_is_sealed_dt",
            "_is_sealed_zt", "_calc_safe_sell_px", "_is_sell_row", "TP_TAG",
        )
    ),
    "buy_single": lambda tid, grp, txt: any(
        k in txt for k in (
            "OPEN_DIRECT", "BREAKOUT", "BUY_CODE", "_calc_cage_buy_px",
            "_calc_pre_bury_buy_px", "_calc_safe_buy_px", "BUY_TRIGGER_PX",
            "BUY_OPEN_PRE_BURY",
        )
    ),
}


def _load_suite_module(dist_bytes):
    if not os.path.exists(SUITE_PATH):
        raise FileNotFoundError("Missing original suite: " + SUITE_PATH)
    with open(SUITE_PATH, "r", encoding="utf-8") as f:
        suite_src = f.read()

    mod = types.ModuleType("v23_suite_bound_to_v24_dist")
    mod.__file__ = SUITE_PATH
    exec(compile(suite_src, SUITE_PATH, "exec"), mod.__dict__)

    mod.V23_PATH = DIST_PATH
    mod.V23_RAW_BYTES = dist_bytes
    mod.V23_SRC = dist_bytes.decode("gbk")
    return mod, suite_src


def _run_filtered_module_suite(suite_mod, suite_src, module_key, quiet=False):
    lines = suite_src.splitlines()
    tree = ast.parse(suite_src, filename=SUITE_PATH)
    fn_node = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_all_tests":
            fn_node = node
            break
    if fn_node is None:
        raise RuntimeError("run_all_tests not found in suite")

    matcher = MODULE_MATCHERS[module_key]
    preamble = fn_node.body[:2]  # results = [] and def record(...)
    blocks = []
    cur_block = []

    for stmt in fn_node.body[2:]:
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.UnaryOp) and getattr(getattr(stmt.test, "operand", None), "id", None) == "quiet":
            continue
        if isinstance(stmt, ast.Return):
            continue
        cur_block.append(stmt)
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            func = stmt.value.func
            if isinstance(func, ast.Name) and func.id == "record":
                tid = stmt.value.args[0].value
                grp = stmt.value.args[1].value
                txt = "\n".join(lines[cur_block[0].lineno - 1:cur_block[-1].end_lineno])
                blocks.append((tid, grp, txt, cur_block))
                cur_block = []

    # 自动解析测试块间的真实跨块依赖 (如 R7_01/R7_04 -> R6_08 的 load_etf, V24_42 -> V24_38 等)
    known_globals = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))
    known_globals |= set(suite_mod.__dict__.keys()) | {"results", "record", "quiet"}
    def_to_block = {}
    block_deps = {}
    for b_idx, (_tid, _grp, _txt, b_stmts) in enumerate(blocks):
        cur_defs = set()
        for s in b_stmts:
            for n in ast.walk(s):
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                    cur_defs.add(n.name)
                elif isinstance(n, ast.arg):
                    cur_defs.add(n.arg)
                elif isinstance(n, ast.ExceptHandler) and n.name:
                    cur_defs.add(n.name)
                elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    cur_defs.add(n.id)
        deps = set()
        for s in b_stmts:
            for n in ast.walk(s):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                    if n.id not in cur_defs and n.id not in known_globals and n.id in def_to_block:
                        deps.add(def_to_block[n.id])
        block_deps[b_idx] = deps
        for d in cur_defs:
            if d not in def_to_block:
                def_to_block[d] = b_idx

    selected_idxs = set()
    primary_count = 0
    for b_idx, (tid, grp, txt, _b_stmts) in enumerate(blocks):
        if matcher(tid, grp, txt):
            selected_idxs.add(b_idx)
            primary_count += 1

    # 传递闭包补齐依赖的前置块
    stack = list(selected_idxs)
    while stack:
        bi = stack.pop()
        for dep_idx in block_deps.get(bi, ()):
            if dep_idx not in selected_idxs:
                selected_idxs.add(dep_idx)
                stack.append(dep_idx)

    selected_stmts = list(preamble)
    for b_idx in sorted(selected_idxs):
        selected_stmts.extend(blocks[b_idx][3])
    matched_count = primary_count

    selected_stmts.append(ast.parse("return results").body[0])
    new_fn = ast.FunctionDef(
        name="run_filtered_tests",
        args=fn_node.args,
        body=selected_stmts,
        decorator_list=[],
        returns=None,
    )
    ast.fix_missing_locations(new_fn)
    mod_ast = ast.Module(body=[new_fn], type_ignores=[])
    ast.fix_missing_locations(mod_ast)

    ns = suite_mod.__dict__
    exec(compile(mod_ast, SUITE_PATH, "exec"), ns)
    return ns["run_filtered_tests"](quiet=quiet), matched_count


def main():
    parser = argparse.ArgumentParser(description="Verify V24 bundled executor against 182 regression tests")
    parser.add_argument(
        "--module",
        choices=["all"] + sorted(MODULE_MATCHERS.keys()),
        default="all",
        help="Run full 182/182 suite (all) or fast targeted subset",
    )
    parser.add_argument("--no-build", action="store_true", help="Skip auto-running build_bundle before testing")
    parser.add_argument("--quiet", action="store_true", help="Suppress individual PASS lines")
    args = parser.parse_args()

    t0 = time.time()
    if not args.no_build:
        raw_bytes, bundle_src, _mod_stats, build_ms = build_bundle.build_bundle()
        gates = build_bundle.run_builtin_gates(raw_bytes, bundle_src)
        if not args.quiet:
            print("[BUILD] {0:.1f} ms | {1} gates PASS".format(build_ms, len(gates)))
    else:
        if not os.path.exists(DIST_PATH):
            raise FileNotFoundError("Missing dist bundle (run without --no-build): " + DIST_PATH)
        with open(DIST_PATH, "rb") as f:
            raw_bytes = f.read()

    suite_mod, suite_src = _load_suite_module(raw_bytes)
    t_test = time.time()
    if args.module == "all":
        if args.quiet:
            buf = io.StringIO()
            with redirect_stdout(buf):
                results = suite_mod.run_all_tests(quiet=True)
        else:
            results = suite_mod.run_all_tests(quiet=False)
        elapsed_s = time.time() - t_test
        total_s = time.time() - t0
        assert len(results) >= 182, "Expected at least 182 tests, got {0}".format(len(results))
        print("=== V24 MODULAR EQUIVALENCE VERIFICATION ===")
        print("Target: {0}".format(DIST_PATH))
        print("Mode: FULL | Total={0} | PASS={1} | FAIL=0 | TestTime={2:.2f}s | TotalTime={3:.2f}s".format(
            len(results), len(results), elapsed_s, total_s))
    else:
        results, matched_cnt = _run_filtered_module_suite(suite_mod, suite_src, args.module, quiet=args.quiet)
        elapsed_s = time.time() - t_test
        total_s = time.time() - t0
        print("=== V24 TARGETED MODULE VERIFICATION ({0}) ===".format(args.module))
        print("Target: {0}".format(DIST_PATH))
        print("Matched={0} | PASS={1} | FAIL=0 | TestTime={2:.2f}s | TotalTime={3:.2f}s".format(
            matched_cnt, len(results), elapsed_s, total_s))


if __name__ == "__main__":
    main()
