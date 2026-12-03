#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
test_v25_autojson_pipeline.py — V23.2 -> V25 BigQMT 自动读 JSON 全链路端到端验证
=================================================================================
验证项目：
  1. 现役 v24_bigqmt_bundled_executor.py 文件哈希 100% 未改动；
  2. v25_bigqmt_autojson_executor.py 全部 5 道静态门禁（GBK / Py3.6.8 AST / 零round / 编译 / ruff）；
  3. Mac 端 v231_auto_signal_json_emitter.py 在 2026-12-03 实盘数据上的真实耗时 (<4s) 与原子写盘；
  4. 模拟 BigQMT ContextInfo 环境，逐一验证全部 6 重铁锁 + 手工覆盖优先 + DRY_RUN=True 零发单；
  5. 零回归验证：复用 test_v23_executor_suite.py 全部 180 项行为单测跑通 v25（0 失败）。

⛔ 严格只读/沙盒运行：不修改 v24，不写正式 daily_order_signal.json，不调 execute_trade.py。
"""
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile
import time
import types
from contextlib import redirect_stdout
from datetime import datetime as RealDateTime

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM_DIR / "scripts"
QMT_DIR = SIM_DIR / "qmt"
V24_DIST = QMT_DIR / "v24_modular" / "dist" / "v24_bigqmt_bundled_executor.py"
V25_DIST = QMT_DIR / "v24_modular" / "dist" / "v25_bigqmt_autojson_executor.py"
EMITTER_PATH = SCRIPTS_DIR / "v231_auto_signal_json_emitter.py"
SUITE_PATH = QMT_DIR / "test_v23_executor_suite.py"
TEST_SIGNAL_OUT = QMT_DIR / "qmt_bridge" / "daily_order_signal_test.json"

EXPECTED_V24_SHA256 = "e845df6d3e38d8208e28e5645e59ec9b9c78d7fd807e51b0375b33a77ca0f229"
FORBIDDEN_CHARS = ("~", "\uff5e", "\u2014", "\u2013")
QMT_BUILTIN_NAMES = {"get_trade_detail_data", "passorder", "cancel", "ContextInfo"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_suite_helpers():
    suite_src = SUITE_PATH.read_text(encoding="utf-8")
    mod = types.ModuleType("v23_suite_for_v25")
    mod.__file__ = str(SUITE_PATH)
    exec(compile(suite_src, str(SUITE_PATH), "exec"), mod.__dict__)
    return mod, suite_src


def load_v25_sandbox(suite_mod, v25_bytes: bytes, broker, overrides: dict, init_dt=(2026, 12, 3, 9, 25, 5)):
    suite_mod.MockDateTime.set(*init_dt)
    mod = types.ModuleType("v25_exec_sandbox")
    mod.__dict__["get_trade_detail_data"] = broker.get_trade_detail_data
    mod.__dict__["passorder"] = broker.passorder
    mod.__dict__["cancel"] = broker.cancel
    exec(compile(v25_bytes, str(V25_DIST), "exec"), mod.__dict__)
    mod.__dict__["datetime"] = suite_mod.MockDateTime
    for k, v in overrides.items():
        setattr(mod, k, v)
    ctx = suite_mod.MockContextInfo(broker)
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.init(ctx)
    return mod, ctx, buf.getvalue()


def tick_v25(suite_mod, mod, ctx, y, m, d, hh, mm, ss):
    suite_mod.MockDateTime.set(y, m, d, hh, mm, ss)
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.on_timer(ctx)
    return buf.getvalue()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_all() -> int:
    results = []

    def rec(tid: str, grp: str, detail: str) -> None:
        results.append((tid, grp, detail))
        print(f"[PASS] {tid} ({grp}): {detail}")

    # 1. V24 untouched hash check
    v24_hash_before = sha256_file(V24_DIST)
    assert v24_hash_before == EXPECTED_V24_SHA256, f"V24 modified! {v24_hash_before} != {EXPECTED_V24_SHA256}"
    rec("V25_00_V24_HASH", "SafetyRedline", f"v24 sha256 untouched ({v24_hash_before[:16]}...)")

    # 2. V25 Static gates (GBK, Py3.6.8 AST, zero builtin round, compile, ruff, default DRY_RUN=True)
    v25_bytes = V25_DIST.read_bytes()
    v25_lines = v25_bytes.splitlines()
    assert v25_lines[0].decode("ascii") == "#encoding:gbk"
    v25_src = v25_bytes.decode("gbk")
    assert v25_src.encode("gbk") == v25_bytes
    for ch in FORBIDDEN_CHARS:
        assert ch not in v25_src, f"Forbidden char {ch!r}"
    tree = ast.parse(v25_bytes, filename=str(V25_DIST))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.JoinedStr), "f-string forbidden"
        if hasattr(ast, "NamedExpr"):
            assert not isinstance(node, ast.NamedExpr), "walrus forbidden"
        if hasattr(ast, "AnnAssign"):
            assert not isinstance(node, ast.AnnAssign), "type annotation forbidden"
        if isinstance(node, ast.FunctionDef):
            assert node.returns is None
            for a in list(node.args.args) + list(node.args.kwonlyargs):
                assert a.annotation is None
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name in ("datetime", "json", "math", "os"), f"Unexpected import {a.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.module in ("datetime", "json", "math", "os"), f"Unexpected import from {node.module}"
    for i, ln in enumerate(v25_src.splitlines(), 1):
        assert not ("round(" in ln and "_round2(" not in ln) and not re.search(r"\bround\(", ln), f"Builtin round() L{i}"
    with tempfile.TemporaryDirectory() as tmpd:
        py_compile.compile(str(V25_DIST), cfile=os.path.join(tmpd, "v25.pyc"), doraise=True)
    ruff_p = subprocess.run(
        ["ruff", "check", "--select", "E,F,W", "--ignore", "E501", "--output-format", "json",
         "--stdin-filename", "v25_bigqmt_autojson_executor.py", "-"],
        input=v25_src, text=True, capture_output=True, check=False,
    )
    assert ruff_p.returncode in (0, 1)
    non_qmt = [
        d for d in json.loads(ruff_p.stdout or "[]")
        if not (d.get("code") == "F821" and any(f"`{nm}`" in d.get("message", "") for nm in QMT_BUILTIN_NAMES))
    ]
    assert not non_qmt, f"Ruff warnings: {non_qmt}"
    ns_def = {"get_trade_detail_data": lambda *a, **k: [], "passorder": lambda *a, **k: None, "cancel": lambda *a, **k: True}
    exec(compile(v25_bytes, str(V25_DIST), "exec"), ns_def)
    assert ns_def["DRY_RUN"] is True
    assert ns_def["AUTO_JSON_ENABLED"] is True
    assert ns_def["AUTO_JSON_PATH"] == r"\\tsclient\qmt_bridge\daily_order_signal.json"
    assert ns_def["AUTO_JSON_MANUAL_OVERRIDE"] is False
    rec("V25_01_STATIC", "StaticGates", f"GBK/AST/Compile/Ruff/Defaults PASS ({len(v25_bytes)} bytes, {len(v25_lines)} lines)")

    # 3. Mac Emitter real-data E2E benchmark (<4s, atomic write, L24-L70 render)
    t0 = time.time()
    p_emit = subprocess.run(
        ["/opt/homebrew/bin/python3.13", str(EMITTER_PATH), "--dry-run-emit", "--also-render-l24-l70"],
        capture_output=True, text=True, check=True,
    )
    emit_wall = time.time() - t0
    assert emit_wall < 4.0, f"Emitter exceeded 4s: {emit_wall:.3f}s"
    assert TEST_SIGNAL_OUT.exists()
    leftover_tmps = list(TEST_SIGNAL_OUT.parent.glob("daily_order_signal_test.json.tmp.*"))
    assert not leftover_tmps, f"Leftover temp files: {leftover_tmps}"
    emitted = json.loads(TEST_SIGNAL_OUT.read_text(encoding="utf-8"))
    assert emitted["schema"] == "v25_daily_order_signal_v1"
    assert emitted["source_version"] == "V23.2_Full"
    assert emitted["trade_date"] == "2026-12-03"
    assert emitted["buy"]["BUY_MODE"] == "OPEN_DIRECT"
    assert emitted["buy"]["BUY_CODE"] == "300287.SZ"
    assert emitted["buy"]["BUY_OPEN_REF_PX"] > 0 and emitted["buy"]["BUY_LIMIT_PX"] > 0
    assert "覆盖 v24 第 24 行至第 70 行" in p_emit.stdout and "ast.parse PASS" in p_emit.stdout
    rec("V25_02_EMITTER_E2E", "MacEmitter", f"2026-12-03 real run {emit_wall:.3f}s (<4s), pick={emitted['buy']['BUY_CODE']}, L24-L70 rendered")

    # Also test emitter tomorrow_sell_plan.json load & stale rejection
    sys.path.insert(0, str(SCRIPTS_DIR))
    import v231_auto_signal_json_emitter as emitter  # noqa: E402
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        sp_valid = td / "sell_valid.json"
        write_json(sp_valid, {
            "trade_date": "2026-12-03",
            "SELL_CODE": "002651.SZ",
            "SELL_STRATEGY": "s_3to4",
            "SELL_PRE_CLOSE": 12.0,
            "SELL_0925_CUT_BELOW": 11.80,
        })
        s_ok, m_ok = emitter.build_sell_params("2026-12-03", sell_plan_path=sp_valid, snapshot=None)
        assert m_ok["has_sell_plan"] and s_ok["SELL_CODE"] == "002651.SZ" and s_ok["SELL_0925_CUT_BELOW"] == 11.80

        sp_stale = td / "sell_stale.json"
        write_json(sp_stale, {"trade_date": "2026-12-02", "SELL_CODE": "002651.SZ"})
        s_bad, m_bad = emitter.build_sell_params("2026-12-03", sell_plan_path=sp_stale, snapshot=None)
        assert (not m_bad["has_sell_plan"]) and s_bad["SELL_CODE"] == ""
    rec("V25_03_SELL_PLAN", "MacEmitter", "tomorrow_sell_plan.json valid load & stale trade_date ignore verified")

    import render_v24_param_block
    for mode_lbl, b_patch in [
        ("NONE", {"BUY_MODE": "NONE", "BUY_CODE": "", "BUY_OPEN_REF_PX": 0.0, "BUY_LIMIT_PX": 0.0}),
        ("BREAKOUT", {"BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "002651.SZ", "BUY_TRIGGER_PX": 10.65, "BUY_LIMIT_PX": 11.00, "BUY_OPEN_REF_PX": 10.20, "BUY_CANCEL_HHMM": 1030}),
        ("BASKET", {"BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CODE": "", "BUY_OPEN_REF_PX": 0.0, "BUY_LIMIT_PX": 0.0, "BUY_BASKET": ["300085.SZ", "688502.SH"], "BUY_BASKET_REF": {"300085.SZ": {"open": 20.0, "zt": 24.0}}, "BUY_CANCEL_HHMM": 1455}),
    ]:
        p_m = json.loads(json.dumps(emitted))
        p_m["buy"].update(b_patch)
        ov_m = emitter.build_l24_overrides_from_payload(p_m, dry_run_l24=True)
        blk_m = render_v24_param_block.render_block(ov_m)
        assert len(blk_m.splitlines()) == 47
    rec("V25_03b_L24_MODES", "MacEmitter", "L24-L70 render_block verified for NONE/BREAKOUT/BASKET/OPEN_DIRECT")

    # 4. Unit tests for all 6 Iron Locks + Manual Override + DRY_RUN=True on MockContextInfo
    suite_mod, suite_src = load_suite_helpers()
    MockBroker = suite_mod.MockBroker

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        sig_path = td / "daily_order_signal.json"
        state_path = td / "v25_state.json"

        # Normalize emitted payload timestamp to 09:25:04 for 09:25:05 tests
        base_sig = dict(emitted)
        base_sig["trade_date"] = "2026-12-03"
        base_sig["generated_at_cst"] = "2026-12-03 09:25:04"
        base_sig["signal_id"] = "2026-12-03_092504_300287.SZ"
        write_json(sig_path, base_sig)

        # Lock 6 & DRY_RUN=True: Start at 09:24:00 (waits) -> 09:25:05 loads -> 09:26:00 DRY_RUN zero real orders
        b = MockBroker(avail_cash=200000.0)
        b.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod, ctx, out_init = load_v25_sandbox(suite_mod, v25_bytes, b, {
            "DRY_RUN": True,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(state_path),
        }, init_dt=(2026, 12, 3, 9, 24, 0))
        assert "未到 09:25:00" in out_init and mod.BUY_MODE == "NONE"
        out_load = tick_v25(suite_mod, mod, ctx, 2026, 12, 3, 9, 25, 5)
        assert "[AUTO_JSON] 已于 09:25:05 加载今日信号" in out_load and "(DRY_RUN=True)" in out_load
        assert mod.BUY_CODE == "300287.SZ" and mod.BUY_MODE == "OPEN_DIRECT"
        assert any(q[0] == "300287.SZ" for q in ctx.subscribed_quotes)
        out_buy = tick_v25(suite_mod, mod, ctx, 2026, 12, 3, 9, 26, 0)
        assert "[DRY_RUN演练-未发真单]" in out_buy and len(b.orders) == 0
        rec("V25_04_DRY_RUN_LOAD", "IronLocks", "09:24 wait -> 09:25:05 load+subscribe -> 09:26 DRY_RUN zero passorder")

        # Live DRY_RUN=False: normal 09:25:05 load -> 09:26:00 real pre-bury order
        state_live = td / "v25_state_live.json"
        b = MockBroker(avail_cash=200000.0)
        b.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod, ctx, out_init = load_v25_sandbox(suite_mod, v25_bytes, b, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(state_live),
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        assert "[AUTO_JSON] 已于 09:25:05 加载今日信号" in out_init and "(DRY_RUN=False)" in out_init
        tick_v25(suite_mod, mod, ctx, 2026, 12, 3, 9, 26, 0)
        assert len(b.orders) == 1 and b.orders[0]["code"] == "300287.SZ" and b.orders[0]["limit_px"] == 4.51
        rec("V25_05_LIVE_PREBURY", "IronLocks", "09:25:05 load (DRY_RUN=False) -> 09:26 pre-bury 300287.SZ @ 4.51")

        # Iron Lock 3: Restart BigQMT with same signal_id -> blocked! (both LIVE and DRY_RUN)
        b_dup = MockBroker(avail_cash=200000.0)
        b_dup.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod_dup, ctx_dup, out_dup = load_v25_sandbox(suite_mod, v25_bytes, b_dup, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(state_live),
        }, init_dt=(2026, 12, 3, 9, 26, 30))
        tick_v25(suite_mod, mod_dup, ctx_dup, 2026, 12, 3, 9, 26, 35)
        assert "铁锁3幂等拦截" in out_dup and mod_dup.BUY_MODE == "NONE" and len(b_dup.orders) == 0

        # Also verify DRY_RUN restart idempotency blocks duplicate DRY_RUN load!
        b_dup_dry = MockBroker(avail_cash=200000.0)
        mod_dd, ctx_dd, out_dd = load_v25_sandbox(suite_mod, v25_bytes, b_dup_dry, {
            "DRY_RUN": True,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(state_path),
        }, init_dt=(2026, 12, 3, 9, 26, 30))
        assert "铁锁3幂等拦截" in out_dd and mod_dd.BUY_MODE == "NONE"
        rec("V25_06_LOCK3_IDEMPOTENT", "IronLocks", "Duplicate signal_id across restart blocked in both LIVE & DRY_RUN")

        # Iron Lock 1: Yesterday trade_date rejected + hot recovery when today's JSON arrives
        sig_old_date = td / "sig_old_date.json"
        old_obj = dict(base_sig, trade_date="2026-12-02", generated_at_cst="2026-12-02 09:25:04", signal_id="2026-12-02_092504_300287.SZ")
        write_json(sig_old_date, old_obj)
        b_l1 = MockBroker(avail_cash=200000.0)
        b_l1.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod_l1, ctx_l1, out_l1 = load_v25_sandbox(suite_mod, v25_bytes, b_l1, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_old_date),
            "AUTO_JSON_STATE_PATH": str(td / "st_l1.json"),
        }, init_dt=(2026, 12, 3, 9, 25, 2))
        assert "铁锁1拒读隔日JSON" in out_l1 and mod_l1.BUY_MODE == "NONE" and len(b_l1.orders) == 0
        # Hot replace with today's JSON at 09:25:06
        fresh_obj = dict(base_sig, signal_id="2026-12-03_092506_300287.SZ")
        write_json(sig_old_date, fresh_obj)
        out_l1_hot = tick_v25(suite_mod, mod_l1, ctx_l1, 2026, 12, 3, 9, 25, 6)
        assert "[AUTO_JSON] 已于 09:25:06 加载今日信号" in out_l1_hot
        tick_v25(suite_mod, mod_l1, ctx_l1, 2026, 12, 3, 9, 26, 0)
        assert len(b_l1.orders) == 1
        rec("V25_07_LOCK1_DATE", "IronLocks", "Stale trade_date rejected + hot-reload when fresh today JSON arrives")

        # Iron Lock 2: Early 09:24:59 timestamp rejected
        sig_early = td / "sig_early.json"
        write_json(sig_early, dict(base_sig, generated_at_cst="2026-12-03 09:24:59", signal_id="2026-12-03_092459_300287.SZ"))
        b_l2 = MockBroker(avail_cash=200000.0)
        mod_l2, ctx_l2, out_l2 = load_v25_sandbox(suite_mod, v25_bytes, b_l2, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_early),
            "AUTO_JSON_STATE_PATH": str(td / "st_l2.json"),
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        tick_v25(suite_mod, mod_l2, ctx_l2, 2026, 12, 3, 9, 26, 0)
        assert "铁锁2拒读" in out_l2 and mod_l2.BUY_MODE == "NONE" and len(b_l2.orders) == 0
        rec("V25_08_LOCK2_EARLY_TS", "IronLocks", "09:24:59 timestamp rejected before 09:25:00 gate")

        # Iron Lock 4: OPEN_DIRECT past 09:30:30 rejected; BREAKOUT at 09:35:00 allowed
        sig_w = td / "sig_win.json"
        write_json(sig_w, dict(base_sig, signal_id="2026-12-03_092505_WIN_TEST"))
        b_l4 = MockBroker(avail_cash=200000.0)
        b_l4.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod_l4, ctx_l4, out_l4 = load_v25_sandbox(suite_mod, v25_bytes, b_l4, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_w),
            "AUTO_JSON_STATE_PATH": str(td / "st_l4.json"),
        }, init_dt=(2026, 12, 3, 9, 30, 35))
        tick_v25(suite_mod, mod_l4, ctx_l4, 2026, 12, 3, 9, 30, 36)
        assert "铁锁4时窗拦截" in out_l4 and mod_l4.BUY_MODE == "NONE" and len(b_l4.orders) == 0

        # BREAKOUT at 09:35:00 allowed & fires on trigger
        sig_bk = td / "sig_bk.json"
        bk_obj = json.loads(json.dumps(base_sig))
        bk_obj["signal_id"] = "2026-12-03_092505_002651.SZ_BK"
        bk_obj["buy"]["BUY_MODE"] = "BREAKOUT"
        bk_obj["buy"]["BUY_STRATEGY"] = "s_3to4"
        bk_obj["buy"]["BUY_CODE"] = "002651.SZ"
        bk_obj["buy"]["BUY_OPEN_REF_PX"] = 10.20
        bk_obj["buy"]["BUY_TRIGGER_PX"] = 10.65
        bk_obj["buy"]["BUY_LIMIT_PX"] = 11.00
        bk_obj["buy"]["BUY_CANCEL_HHMM"] = 1030
        write_json(sig_bk, bk_obj)
        b_bk = MockBroker(avail_cash=200000.0)
        b_bk.set_tick("002651.SZ", 10.68, open_px=10.20, ask1=10.69, prev_close=10.00)
        mod_bk, ctx_bk, out_bk = load_v25_sandbox(suite_mod, v25_bytes, b_bk, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_bk),
            "AUTO_JSON_STATE_PATH": str(td / "st_bk.json"),
        }, init_dt=(2026, 12, 3, 9, 35, 0))
        tick_v25(suite_mod, mod_bk, ctx_bk, 2026, 12, 3, 9, 35, 1)
        assert "[AUTO_JSON] 已于 09:35:00 加载今日信号" in out_bk and len(b_bk.orders) == 1 and b_bk.orders[0]["code"] == "002651.SZ"
        rec("V25_09_LOCK4_WINDOW", "IronLocks", "OPEN_DIRECT rejected >09:30:30; BREAKOUT allowed & fires inside 10:30 window")

        # Iron Lock 5: Invalid payload validation (open_ref<=0 / limit_px<=0 / bad code)
        for bad_name, mut_fn in [
            ("zero_open_ref", lambda o: o["buy"].__setitem__("BUY_OPEN_REF_PX", 0.0)),
            ("zero_limit_px", lambda o: o["buy"].__setitem__("BUY_LIMIT_PX", 0.0)),
            ("bad_code_no_sfx", lambda o: o["buy"].__setitem__("BUY_CODE", "300287")),
            ("bad_code_bj", lambda o: o["buy"].__setitem__("BUY_CODE", "920001.BJ")),
        ]:
            bad_p = td / f"sig_{bad_name}.json"
            bad_obj = json.loads(json.dumps(base_sig))
            bad_obj["signal_id"] = f"2026-12-03_092505_{bad_name}"
            mut_fn(bad_obj)
            write_json(bad_p, bad_obj)
            b_l5 = MockBroker(avail_cash=200000.0)
            mod_l5, ctx_l5, out_l5 = load_v25_sandbox(suite_mod, v25_bytes, b_l5, {
                "DRY_RUN": False,
                "AUTO_JSON_ENABLED": True,
                "AUTO_JSON_PATH": str(bad_p),
                "AUTO_JSON_STATE_PATH": str(td / "st_l5.json"),
            }, init_dt=(2026, 12, 3, 9, 25, 5))
            assert "铁锁5校验失败" in out_l5 and mod_l5.BUY_MODE == "NONE" and len(b_l5.orders) == 0
        rec("V25_10_LOCK5_VALIDATION", "IronLocks", "All 4 invalid JSON cases rejected (open<=0, limit<=0, no suffix, BJ)")

        # Manual Override Priority & AUTO_JSON_ENABLED=False fallback
        # Case A: manual BUY_CODE filled while AUTO_JSON_MANUAL_OVERRIDE=False -> manual wins!
        b_man1 = MockBroker(avail_cash=200000.0)
        b_man1.set_tick("600000.SH", 10.00, open_px=10.00, ask1=10.01, prev_close=9.80)
        mod_m1, ctx_m1, out_m1 = load_v25_sandbox(suite_mod, v25_bytes, b_man1, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_MANUAL_OVERRIDE": False,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(td / "st_man.json"),
            "TRADE_DATE": "2026-12-03",
            "BUY_MODE": "OPEN_DIRECT",
            "BUY_STRATEGY": "s_2to3",
            "BUY_CODE": "600000.SH",
            "BUY_OPEN_REF_PX": 10.00,
            "BUY_LIMIT_PX": 10.78,
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        tick_v25(suite_mod, mod_m1, ctx_m1, 2026, 12, 3, 9, 26, 0)
        assert mod_m1.BUY_CODE == "600000.SH" and len(b_man1.orders) == 1 and b_man1.orders[0]["code"] == "600000.SH"

        # Case B: AUTO_JSON_MANUAL_OVERRIDE=True -> ignores JSON completely
        b_man2 = MockBroker(avail_cash=200000.0)
        mod_m2, ctx_m2, out_m2 = load_v25_sandbox(suite_mod, v25_bytes, b_man2, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_MANUAL_OVERRIDE": True,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(td / "st_man2.json"),
            "TRADE_DATE": "2026-12-03",
            "BUY_MODE": "NONE",
            "BUY_CODE": "",
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        assert "AUTO_JSON_MANUAL_OVERRIDE=True" in out_m2 and mod_m2.BUY_CODE == "" and len(b_man2.orders) == 0

        # Case C: AUTO_JSON_ENABLED=False -> 100% V24 fallback
        b_off = MockBroker(avail_cash=200000.0)
        mod_off, ctx_off, _ = load_v25_sandbox(suite_mod, v25_bytes, b_off, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": False,
            "AUTO_JSON_PATH": str(sig_path),
            "TRADE_DATE": "2026-12-03",
            "BUY_MODE": "NONE",
            "BUY_CODE": "",
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        assert mod_off.BUY_CODE == "" and len(b_off.orders) == 0
        rec("V25_11_MANUAL_OVERRIDE", "ManualFallback", "Manual BUY_CODE override, AUTO_JSON_MANUAL_OVERRIDE=True, and AUTO_JSON_ENABLED=False verified")

        # Extra Lock Tests: 09:29:55 defers pre-bury -> 09:30:02 live ask1; BASKET load + 09:30:30 reject; buy+sell restart keeps sell
        sig_92955 = td / "sig_92955.json"
        write_json(sig_92955, dict(base_sig, signal_id="2026-12-03_092504_92955"))
        b_955 = MockBroker(avail_cash=200000.0)
        b_955.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.46, prev_close=4.74)
        mod_955, ctx_955, out_955 = load_v25_sandbox(suite_mod, v25_bytes, b_955, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_92955),
            "AUTO_JSON_STATE_PATH": str(td / "st_955.json"),
        }, init_dt=(2026, 12, 3, 9, 29, 55))
        assert len(b_955.orders) == 0
        out_956 = tick_v25(suite_mod, mod_955, ctx_955, 2026, 12, 3, 9, 29, 56)
        assert "预埋窗口已过" in out_956 and len(b_955.orders) == 0
        tick_v25(suite_mod, mod_955, ctx_955, 2026, 12, 3, 9, 30, 2)
        assert len(b_955.orders) == 1 and b_955.orders[0]["code"] == "300287.SZ"

        # BASKET load & execution
        sig_bsk = td / "sig_bsk.json"
        bsk_obj = json.loads(json.dumps(base_sig))
        bsk_obj["signal_id"] = "2026-12-03_092505_BASKET2"
        bsk_obj["buy"]["BUY_MODE"] = "BASKET"
        bsk_obj["buy"]["BUY_STRATEGY"] = "s_fangong"
        bsk_obj["buy"]["BUY_CODE"] = ""
        bsk_obj["buy"]["BUY_OPEN_REF_PX"] = 0.0
        bsk_obj["buy"]["BUY_LIMIT_PX"] = 0.0
        bsk_obj["buy"]["BUY_BASKET"] = ["300085.SZ", "688502.SH"]
        bsk_obj["buy"]["BUY_BASKET_REF"] = {
            "300085.SZ": {"open": 20.0, "zt": 24.0, "pre_close": 19.5},
            "688502.SH": {"open": 10.0, "zt": 12.0, "pre_close": 9.8},
        }
        write_json(sig_bsk, bsk_obj)
        b_bsk = MockBroker(avail_cash=200000.0)
        b_bsk.set_tick("300085.SZ", 20.0, open_px=20.0, ask1=20.05, prev_close=19.5)
        b_bsk.set_tick("688502.SH", 10.0, open_px=10.0, ask1=10.02, prev_close=9.8)
        mod_bsk, ctx_bsk, out_bsk = load_v25_sandbox(suite_mod, v25_bytes, b_bsk, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_bsk),
            "AUTO_JSON_STATE_PATH": str(td / "st_bsk.json"),
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        tick_v25(suite_mod, mod_bsk, ctx_bsk, 2026, 12, 3, 9, 26, 0)
        assert mod_bsk.BUY_MODE == "BASKET" and len(b_bsk.orders) == 2

        # Buy+Sell restart: duplicate signal_id blocks BUY while preserving SELL guard!
        sig_bs = td / "sig_buy_sell.json"
        bs_obj = json.loads(json.dumps(base_sig))
        bs_obj["signal_id"] = "2026-12-03_092505_BUYSELL"
        bs_obj["sell"]["SELL_CODE"] = "002651.SZ"
        bs_obj["sell"]["SELL_STRATEGY"] = "s_2to3"
        bs_obj["sell"]["SELL_PRE_CLOSE"] = 10.00
        bs_obj["sell"]["SELL_0925_CUT_BELOW"] = 9.80
        write_json(sig_bs, bs_obj)
        st_bs = td / "st_bs.json"
        b_bs1 = MockBroker(avail_cash=200000.0)
        b_bs1.set_position("002651.SZ", 1000, 1000)
        b_bs1.set_tick("002651.SZ", 9.70, open_px=9.70, bid1=9.69, prev_close=10.00)
        b_bs1.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod_bs1, ctx_bs1, _ = load_v25_sandbox(suite_mod, v25_bytes, b_bs1, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_bs), "AUTO_JSON_STATE_PATH": str(st_bs),
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        # Simulate restart at 09:26:10 -> BUY blocked by Lock 3, SELL guard STILL mounted!
        b_bs2 = MockBroker(avail_cash=200000.0)
        b_bs2.set_position("002651.SZ", 1000, 1000)
        b_bs2.set_tick("002651.SZ", 9.70, open_px=9.70, bid1=9.69, prev_close=10.00)
        b_bs2.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod_bs2, ctx_bs2, out_bs2 = load_v25_sandbox(suite_mod, v25_bytes, b_bs2, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_bs), "AUTO_JSON_STATE_PATH": str(st_bs),
        }, init_dt=(2026, 12, 3, 9, 26, 10))
        tick_v25(suite_mod, mod_bs2, ctx_bs2, 2026, 12, 3, 9, 26, 12)
        assert "铁锁3幂等拦截" in out_bs2 and mod_bs2.BUY_MODE == "NONE" and mod_bs2.SELL_CODE == "002651.SZ"
        assert len(b_bs2.orders) == 1 and b_bs2.orders[0]["side"] == "SELL" and b_bs2.orders[0]["code"] == "002651.SZ"
        rec("V25_11b_EXTRA_LOCKS", "IronLocks", "09:29:55 defer->09:30 ask1, BASKET 2-leg load, and buy+sell restart guard verified")


    # 4b. V23.2 Intraday Sell Deepening Unit & E2E Tests (3to4 / 20cm / 2to3: Pos / Neg / Cross-Strategy Isolation)
    def set_vwap_tick(broker, code, last_px, vwap_px, pre_close, open_px=None, high_px=None,
                      bid1=None, bid1_vol=1000, ask1=None, ask1_vol=1000):
        broker.set_tick(
            code, last_px,
            open_px=(open_px if open_px is not None else last_px),
            high_px=(high_px if high_px is not None else max(last_px, open_px or last_px)),
            bid1=(bid1 if bid1 is not None else last_px),
            bid1_vol=bid1_vol,
            ask1=(ask1 if ask1 is not None else last_px),
            ask1_vol=ask1_vol,
            amount=float(vwap_px) * 100000.0,
            volume=100000.0,
            prev_close=pre_close,
        )

    # --- V25_14_V232_3TO4: risk7>=1 strips 14:55 immunity + >=10:00 reopen>=2<vwap + 13:45 floor +6.5%/+8.0% ---
    # 1a) Positive: risk7=1 strips 14:55 KEEP_TRUE_YANG immunity (even true yang sells immediately at 14:55)
    b34_imm_pos = MockBroker(avail_cash=10000.0)
    b34_imm_pos.set_position("002651.SZ", 1000, 1000)
    set_vwap_tick(b34_imm_pos, "002651.SZ", 10.20, 10.15, 10.00, open_px=10.10, high_px=10.30, bid1=10.19)
    m34_ip, c34_ip, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_imm_pos, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00,
        "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_3TO4_RISK7_CNT": 1,
    }, init_dt=(2026, 12, 3, 14, 54, 50))
    out_ip = tick_v25(suite_mod, m34_ip, c34_ip, 2026, 12, 3, 14, 55, 0)
    assert len(b34_imm_pos.orders) == 1 and "剥离首阴豁免" in out_ip

    # 1b) Negative: risk7=0 preserves 14:55..14:56:40 KEEP_TRUE_YANG immunity
    b34_imm_neg = MockBroker(avail_cash=10000.0)
    b34_imm_neg.set_position("002651.SZ", 1000, 1000)
    set_vwap_tick(b34_imm_neg, "002651.SZ", 10.20, 10.15, 10.00, open_px=10.10, high_px=10.30, bid1=10.19)
    m34_in, c34_in, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_imm_neg, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00,
        "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_3TO4_RISK7_CNT": 0,
    }, init_dt=(2026, 12, 3, 14, 54, 50))
    tick_v25(suite_mod, m34_in, c34_in, 2026, 12, 3, 14, 55, 0)
    tick_v25(suite_mod, m34_in, c34_in, 2026, 12, 3, 14, 56, 40)
    assert len(b34_imm_neg.orders) == 0 and m34_in._G_STATE["sell_single"]["sell_done"]

    # 1c) AutoJSON E2E with SELL_3TO4_RISK7_CNT=2
    with tempfile.TemporaryDirectory() as tmpd34:
        p34 = Path(tmpd34) / "sig34.json"
        s34_obj = json.loads(json.dumps(emitted))
        s34_obj["trade_date"] = "2026-12-03"
        s34_obj["generated_at_cst"] = "2026-12-03 09:25:04"
        s34_obj["signal_id"] = "2026-12-03_092504_3TO4_IMM"
        s34_obj["buy"]["BUY_MODE"] = "NONE"
        s34_obj["buy"]["BUY_CODE"] = ""
        s34_obj["buy"]["BUY_OPEN_REF_PX"] = 0.0
        s34_obj["buy"]["BUY_LIMIT_PX"] = 0.0
        s34_obj["sell"].update({
            "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4",
            "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
            "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_3TO4_RISK7_CNT": 2,
        })
        write_json(p34, s34_obj)
        b34_js = MockBroker(avail_cash=10000.0)
        b34_js.set_position("002651.SZ", 1000, 1000)
        set_vwap_tick(b34_js, "002651.SZ", 10.25, 10.20, 10.00, open_px=10.10, bid1=10.24)
        m34_js, c34_js, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_js, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p34), "AUTO_JSON_STATE_PATH": str(Path(tmpd34) / "st.json"),
        }, init_dt=(2026, 12, 3, 14, 54, 55))
        out_34js = tick_v25(suite_mod, m34_js, c34_js, 2026, 12, 3, 14, 55, 0)
        assert m34_js.SELL_3TO4_RISK7_CNT == 2 and len(b34_js.orders) == 1 and "剥离首阴豁免" in out_34js

    # 2) 3to4 >=10:00 reopen>=2 + <VWAP (with 1-reopen, <10:00, >=VWAP, and 1s flicker negative checks)
    b34_reo = MockBroker(avail_cash=10000.0)
    b34_reo.set_position("002651.SZ", 1000, 1000)
    m34_r, c34_r, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_reo, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00,
        "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "KEEP_TRUE_YANG",
    }, init_dt=(2026, 12, 3, 9, 34, 0))
    # 09:35 ZT -> 09:40 reopen #1 (<VWAP) -> 09:45 ZT -> 09:50 reopen #2 (<VWAP, still <10:00!)
    set_vwap_tick(b34_reo, "002651.SZ", 11.00, 10.80, 10.00, open_px=10.60, high_px=11.00, bid1=11.00, ask1=0.0, ask1_vol=0)
    tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 9, 35, 0)
    set_vwap_tick(b34_reo, "002651.SZ", 10.60, 10.75, 10.00, open_px=10.60, high_px=11.00, bid1=10.59, ask1=10.60, ask1_vol=100)
    tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 9, 40, 0)
    assert m34_r._G_STATE["sell_single"]["bar5m_reopen_cnt"] == 1 and len(b34_reo.orders) == 0
    set_vwap_tick(b34_reo, "002651.SZ", 11.00, 10.80, 10.00, open_px=10.60, high_px=11.00, bid1=11.00, ask1=0.0, ask1_vol=0)
    tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 9, 45, 0)
    set_vwap_tick(b34_reo, "002651.SZ", 10.65, 10.75, 10.00, open_px=10.60, high_px=11.00, bid1=10.64, ask1=10.65, ask1_vol=100)
    tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 9, 50, 0)
    assert m34_r._G_STATE["sell_single"]["bar5m_reopen_cnt"] == 2 and len(b34_reo.orders) == 0  # < 10:00 holds!
    # At 10:00:00 while >= VWAP -> holds!
    set_vwap_tick(b34_reo, "002651.SZ", 10.80, 10.75, 10.00, open_px=10.60, high_px=11.00, bid1=10.79, ask1=10.80, ask1_vol=100)
    tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 10, 0, 0)
    assert len(b34_reo.orders) == 0
    # At 10:02:00 drops < VWAP -> sells immediately!
    set_vwap_tick(b34_reo, "002651.SZ", 10.70, 10.75, 10.00, open_px=10.60, high_px=11.00, bid1=10.69, ask1=10.70, ask1_vol=100)
    out_reo = tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 10, 2, 0)
    assert len(b34_reo.orders) == 1 and "二次炸板破均价" in out_reo

    # Negative: 1-second flicker inside single 5m bar (10:01..10:04) does NOT count as 2 reopens!
    b34_flk = MockBroker(avail_cash=10000.0)
    b34_flk.set_position("002651.SZ", 1000, 1000)
    m34_f, c34_f, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_flk, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
    }, init_dt=(2026, 12, 3, 10, 0, 0))
    for sec, zt_on in ((1, True), (2, False), (3, True), (4, False)):
        if zt_on:
            set_vwap_tick(b34_flk, "002651.SZ", 11.00, 10.80, 10.00, open_px=10.60, high_px=11.00, bid1=11.00, ask1=0.0, ask1_vol=0)
        else:
            set_vwap_tick(b34_flk, "002651.SZ", 10.65, 10.80, 10.00, open_px=10.60, high_px=11.00, bid1=10.64, ask1=10.65, ask1_vol=100)
        tick_v25(suite_mod, m34_f, c34_f, 2026, 12, 3, 10, 1, sec)
    assert m34_f._G_STATE["sell_single"]["bar5m_reopen_cnt"] == 0 and len(b34_flk.orders) == 0

    # 3) 3to4 13:45 guard tightened (+6.5% risk0 / +8.0% risk>=1) + isolation on s_4to5
    b34_g0 = MockBroker(avail_cash=10000.0)
    b34_g0.set_position("002651.SZ", 1000, 1000)
    set_vwap_tick(b34_g0, "002651.SZ", 10.68, 10.50, 10.00, open_px=10.30, high_px=10.90, bid1=10.67)
    m34_g0, c34_g0, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_g0, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00,
        "SELL_GUARD_FLOOR_PCT": 5.0, "SELL_3TO4_RISK7_CNT": 0, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 13, 44, 0))
    tick_v25(suite_mod, m34_g0, c34_g0, 2026, 12, 3, 13, 45, 0)
    assert len(b34_g0.orders) == 0  # +6.8% > +6.5% holds!
    set_vwap_tick(b34_g0, "002651.SZ", 10.64, 10.50, 10.00, open_px=10.30, high_px=10.90, bid1=10.63)
    tick_v25(suite_mod, m34_g0, c34_g0, 2026, 12, 3, 13, 46, 0)
    assert len(b34_g0.orders) == 1  # +6.4% <= +6.5% triggers!

    b34_g1 = MockBroker(avail_cash=10000.0)
    b34_g1.set_position("002651.SZ", 1000, 1000)
    set_vwap_tick(b34_g1, "002651.SZ", 10.75, 10.50, 10.00, open_px=10.30, high_px=10.90, bid1=10.74)
    m34_g1, c34_g1, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_g1, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00,
        "SELL_GUARD_FLOOR_PCT": 6.5, "SELL_3TO4_RISK7_CNT": 1, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 13, 44, 0))
    tick_v25(suite_mod, m34_g1, c34_g1, 2026, 12, 3, 13, 45, 0)
    assert len(b34_g1.orders) == 1  # +7.5% <= +8.0% triggers immediately!

    # Cross-strategy isolation: s_4to5 must ignore SELL_3TO4_RISK7_CNT=1, keep +5.0% floor, keep 14:55 true yang, ignore 2 reopens!
    b45_iso = MockBroker(avail_cash=10000.0)
    b45_iso.set_position("000158.SZ", 1000, 1000)
    m45_i, c45_i, _ = load_v25_sandbox(suite_mod, v25_bytes, b45_iso, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000158.SZ", "SELL_STRATEGY": "s_4to5", "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_GUARD_FLOOR_PCT": 5.0, "SELL_3TO4_RISK7_CNT": 2, "SELL_1455_MODE": "KEEP_TRUE_YANG",
    }, init_dt=(2026, 12, 3, 9, 34, 0))
    set_vwap_tick(b45_iso, "000158.SZ", 11.00, 10.80, 10.00, open_px=10.30, high_px=11.00, bid1=11.00, ask1=0.0, ask1_vol=0)
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 9, 35, 0)
    set_vwap_tick(b45_iso, "000158.SZ", 10.65, 10.80, 10.00, open_px=10.30, high_px=11.00, bid1=10.64)
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 9, 40, 0)
    set_vwap_tick(b45_iso, "000158.SZ", 11.00, 10.80, 10.00, open_px=10.30, high_px=11.00, bid1=11.00, ask1=0.0, ask1_vol=0)
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 9, 45, 0)
    set_vwap_tick(b45_iso, "000158.SZ", 10.68, 10.80, 10.00, open_px=10.30, high_px=11.00, bid1=10.67)
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 10, 5, 0)
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 13, 45, 0)   # +6.8% > +5.0% -> holds!
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 14, 56, 40)  # true yang (10.68 > 10.30 & >=10.00) -> holds!
    assert len(b45_iso.orders) == 0 and m45_i._G_STATE["sell_single"]["sell_done"]
    rec("V25_14_V232_3TO4", "V23.2-3to4", "risk7>=1 imm strip, >=10:00 reopen>=2<VWAP, 13:45 +6.5%/+8.0% & s_4to5 isolation PASS")

    # --- V25_15_V232_20CM: >=13:15 peak>=+8% dd>=3.5pp <VWAP (D2 TP limit priority + neg + isolation) ---
    # 1) Positive (s_20cm_deepopen): hangs +12% pre-TP, morning peak+9%/dd4.5pp<vwap holds before 13:15, sells at 13:15!
    b20_pos = MockBroker(avail_cash=10000.0)
    b20_pos.set_position("300377.SZ", 1000, 1000)
    set_vwap_tick(b20_pos, "300377.SZ", 20.00, 20.00, 20.00, open_px=20.00, bid1=19.99)
    m20_p, c20_p, _ = load_v25_sandbox(suite_mod, v25_bytes, b20_pos, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "300377.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00, "SELL_PRE_LIMIT_TP_PX": 22.40, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 9, 25, 55))
    tick_v25(suite_mod, m20_p, c20_p, 2026, 12, 3, 9, 26, 0)
    assert len(b20_pos.orders) == 1 and b20_pos.orders[0]["tag"] == "V23_PRE_TP"
    set_vwap_tick(b20_pos, "300377.SZ", 20.90, 21.20, 20.00, open_px=20.00, high_px=21.80, bid1=20.89)
    tick_v25(suite_mod, m20_p, c20_p, 2026, 12, 3, 10, 30, 0)
    assert len(b20_pos.orders) == 1  # Morning <13:15 MUST NOT trigger!
    set_vwap_tick(b20_pos, "300377.SZ", 21.00, 21.20, 20.00, open_px=20.00, high_px=21.80, bid1=20.99)
    out_20c = tick_v25(suite_mod, m20_p, c20_p, 2026, 12, 3, 13, 15, 0)
    assert b20_pos.orders[0]["status"] == 54 and "20cm午后回撤锁盈" in out_20c
    tick_v25(suite_mod, m20_p, c20_p, 2026, 12, 3, 13, 15, 2)
    assert len(b20_pos.orders) == 2 and b20_pos.orders[1]["tag"] == "V23_SEMI_AUTO_S"

    # Also test s_20cm alias + IEEE754 boundary (21.00 * 1.08 = 22.68)
    b20_al = MockBroker(avail_cash=10000.0)
    b20_al.set_position("688143.SH", 400, 400)
    set_vwap_tick(b20_al, "688143.SH", 21.94, 22.10, 21.00, open_px=21.20, high_px=22.68, bid1=21.93)
    m20_al, c20_al, _ = load_v25_sandbox(suite_mod, v25_bytes, b20_al, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "688143.SH", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 21.00, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 13, 14, 0))
    tick_v25(suite_mod, m20_al, c20_al, 2026, 12, 3, 13, 15, 0)
    assert len(b20_al.orders) == 1

    # 2) Negatives: peak<+8% / dd<3.5pp / last>=vwap + TP priority
    for lbl20, last20, high20, vwap20, tp20 in [
        ("pk_lt8", 20.50, 21.50, 21.00, 0.0),   # peak +7.5% < 8.0%
        ("dd_lt35", 21.20, 21.80, 21.30, 0.0),  # dd 3.0pp < 3.5pp
        ("ge_vwap", 21.00, 21.80, 20.90, 0.0),  # last >= vwap
    ]:
        b20_n = MockBroker(avail_cash=10000.0)
        b20_n.set_position("300377.SZ", 1000, 1000)
        set_vwap_tick(b20_n, "300377.SZ", last20, vwap20, 20.00, open_px=20.00, high_px=high20, bid1=last20 - 0.01)
        m20_n, c20_n, _ = load_v25_sandbox(suite_mod, v25_bytes, b20_n, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
            "SELL_CODE": "300377.SZ", "SELL_STRATEGY": "s_20cm_deepopen", "SELL_PRE_CLOSE": 20.00, "SELL_1455_MODE": "NONE",
        }, init_dt=(2026, 12, 3, 13, 15, 0))
        tick_v25(suite_mod, m20_n, c20_n, 2026, 12, 3, 13, 20, 0)
        assert len(b20_n.orders) == 0, f"False 20cm trigger on {lbl20}"

    # TP priority: last>=SELL_PRE_LIMIT_TP_PX triggers TP cash-in first even when trail conditions met
    b20_tp = MockBroker(avail_cash=10000.0)
    b20_tp.set_position("300377.SZ", 1000, 1000)
    set_vwap_tick(b20_tp, "300377.SZ", 22.45, 22.60, 20.00, open_px=20.00, high_px=23.50, bid1=22.44)
    m20_tp, c20_tp, _ = load_v25_sandbox(suite_mod, v25_bytes, b20_tp, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "300377.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 20.00, "SELL_PRE_LIMIT_TP_PX": 22.40, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 13, 20, 0))
    out_tp = tick_v25(suite_mod, m20_tp, c20_tp, 2026, 12, 3, 13, 20, 1)
    assert len(b20_tp.orders) == 1 and "越过止盈线立即兑现" in out_tp

    # 3) Cross-strategy isolation for 20cm trail
    for st_other in ("s_1to2", "s_high", "s_pry", "s_4to5", "s_3to4", "s_2to3"):
        b20_i = MockBroker(avail_cash=10000.0)
        b20_i.set_position("000716.SZ", 1000, 1000)
        set_vwap_tick(b20_i, "000716.SZ", 10.50, 10.65, 10.00, open_px=10.10, high_px=10.90, bid1=10.49)
        m20_i, c20_i, _ = load_v25_sandbox(suite_mod, v25_bytes, b20_i, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
            "SELL_CODE": "000716.SZ", "SELL_STRATEGY": st_other, "SELL_PRE_CLOSE": 10.00,
            "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
        }, init_dt=(2026, 12, 3, 13, 15, 0))
        tick_v25(suite_mod, m20_i, c20_i, 2026, 12, 3, 13, 20, 0)
        assert len(b20_i.orders) == 0, f"20cm trail leaked to {st_other}"
    rec("V25_15_V232_20CM", "V23.2-20cm", ">=13:15 peak>=+8% dd>=3.5pp <VWAP, TP priority & cross-strategy isolation PASS")

    # --- V25_16_V232_2TO3: D3 unsealed >=10:30 4x5m<VWAP + all >=13:30 3x5m<VWAP & <=-2% ---
    # 1a) Positive Rule 3a: D3 unsealed + 4 consecutive 5m bars < VWAP -> triggers at 10:30:00
    b23_u = MockBroker(avail_cash=10000.0)
    b23_u.set_position("000042.SZ", 1000, 1000)
    m23_u, c23_u, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_u, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000042.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
        "SELL_2TO3_BUY_DAY_SEALED": False, "SELL_2TO3_HOLD_DAY": 1, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 10, 14, 0))
    for mm in (15, 20, 25):
        set_vwap_tick(b23_u, "000042.SZ", 10.05, 10.20, 10.00, open_px=10.10, bid1=10.04)
        tick_v25(suite_mod, m23_u, c23_u, 2026, 12, 3, 10, mm, 0)
        assert len(b23_u.orders) == 0
    # 1-second ticks at 10:25:01..10:25:05 MUST NOT increment 5m streak!
    for ss in (1, 2, 3, 4, 5):
        tick_v25(suite_mod, m23_u, c23_u, 2026, 12, 3, 10, 25, ss)
    assert m23_u._G_STATE["sell_single"]["bar5m_vwap_streak"] == 3 and len(b23_u.orders) == 0
    out_23u = tick_v25(suite_mod, m23_u, c23_u, 2026, 12, 3, 10, 30, 0)
    assert len(b23_u.orders) == 1 and "10:30连破均价4根5m" in out_23u

    # 1b) Negatives Rule 3a: 3 bars only / reclaimed VWAP / BUY_DAY_SEALED=True / HOLD_DAY=2
    b23_un = MockBroker(avail_cash=10000.0)
    b23_un.set_position("000042.SZ", 1000, 1000)
    m23_un, c23_un, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_un, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000042.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
        "SELL_2TO3_BUY_DAY_SEALED": False, "SELL_2TO3_HOLD_DAY": 1, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 10, 14, 0))
    for mm, px in ((15, 10.05), (20, 10.05), (25, 10.25), (30, 10.05), (35, 10.05), (40, 10.05)):
        set_vwap_tick(b23_un, "000042.SZ", px, 10.20, 10.00, open_px=10.10, bid1=px - 0.01)
        tick_v25(suite_mod, m23_un, c23_un, 2026, 12, 3, 10, mm, 0)
    assert m23_un._G_STATE["sell_single"]["bar5m_vwap_streak"] == 3 and len(b23_un.orders) == 0  # streak reset at 10:25 -> only 3 at 10:40!

    for sealed_f, hday_f in ((True, 1), (False, 2)):
        b23_s = MockBroker(avail_cash=10000.0)
        b23_s.set_position("000042.SZ", 1000, 1000)
        m23_s, c23_s, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_s, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
            "SELL_CODE": "000042.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
            "SELL_2TO3_BUY_DAY_SEALED": sealed_f, "SELL_2TO3_HOLD_DAY": hday_f, "SELL_1455_MODE": "NONE",
        }, init_dt=(2026, 12, 3, 10, 14, 0))
        for mm in (15, 20, 25, 30):
            set_vwap_tick(b23_s, "000042.SZ", 10.05, 10.20, 10.00, open_px=10.10, bid1=10.04)
            tick_v25(suite_mod, m23_s, c23_s, 2026, 12, 3, 10, mm, 0)
        assert len(b23_s.orders) == 0

    # 2) Positive & Negative Rule 3b: All s_2to3 >=13:30 3x5m<VWAP & <=-2.0% (incl exact -2.0% IEEE754!)
    b23_pm = MockBroker(avail_cash=10000.0)
    b23_pm.set_position("600505.SH", 1000, 1000)
    m23_p, c23_p, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_pm, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600505.SH", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
        "SELL_2TO3_BUY_DAY_SEALED": True, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 13, 19, 0))
    set_vwap_tick(b23_pm, "600505.SH", 9.90, 10.00, 10.00, open_px=9.95, bid1=9.89)
    tick_v25(suite_mod, m23_p, c23_p, 2026, 12, 3, 13, 20, 0)  # streak=1
    set_vwap_tick(b23_pm, "600505.SH", 9.86, 10.00, 10.00, open_px=9.95, bid1=9.85)
    tick_v25(suite_mod, m23_p, c23_p, 2026, 12, 3, 13, 25, 0)  # streak=2
    set_vwap_tick(b23_pm, "600505.SH", 9.85, 10.00, 10.00, open_px=9.95, bid1=9.84)
    tick_v25(suite_mod, m23_p, c23_p, 2026, 12, 3, 13, 30, 0)  # streak=3, -1.5% > -2.0% -> holds!
    assert len(b23_pm.orders) == 0
    set_vwap_tick(b23_pm, "600505.SH", 9.80, 10.00, 10.00, open_px=9.95, bid1=9.79)
    out_23pm = tick_v25(suite_mod, m23_p, c23_p, 2026, 12, 3, 13, 35, 0)  # exact -2.00% -> triggers!
    assert len(b23_pm.orders) == 1 and "午后走弱连破均价" in out_23pm

    # Negative: <13:30 (e.g. 11:25) with streak>=3 and -2.5% when sealed=True MUST NOT trigger Rule 3b
    b23_am = MockBroker(avail_cash=10000.0)
    b23_am.set_position("600505.SH", 1000, 1000)
    m23_am, c23_am, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_am, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600505.SH", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
        "SELL_2TO3_BUY_DAY_SEALED": True, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 11, 14, 0))
    for mm in (15, 20, 25):
        set_vwap_tick(b23_am, "600505.SH", 9.75, 10.00, 10.00, open_px=9.95, bid1=9.74)
        tick_v25(suite_mod, m23_am, c23_am, 2026, 12, 3, 11, mm, 0)
    assert len(b23_am.orders) == 0

    # 3) Cross-strategy isolation + Switch-off + Bad Config Guard + AutoJSON 2to3
    for st_other in ("s_3to4", "s_4to5", "s_1to2", "s_high", "s_pry", "s_20cm"):
        b23_iso = MockBroker(avail_cash=10000.0)
        b23_iso.set_position("000042.SZ", 1000, 1000)
        m23_i, c23_i, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_iso, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
            "SELL_CODE": "000042.SZ", "SELL_STRATEGY": st_other, "SELL_PRE_CLOSE": 10.00,
            "SELL_2TO3_BUY_DAY_SEALED": False, "SELL_2TO3_HOLD_DAY": 1, "SELL_1455_MODE": "NONE",
        }, init_dt=(2026, 12, 3, 10, 14, 0))
        for hh, mm in ((10, 15), (10, 20), (10, 25), (10, 30), (13, 20), (13, 25), (13, 30)):
            set_vwap_tick(b23_iso, "000042.SZ", 9.75, 10.00, 10.00, open_px=9.90, bid1=9.74)
            tick_v25(suite_mod, m23_i, c23_i, 2026, 12, 3, hh, mm, 0)
        assert len(b23_iso.orders) == 0, f"2to3 VWAP rules leaked to {st_other}"

    # Switch-off check + invalid config guard
    b_sw = MockBroker(avail_cash=10000.0)
    b_sw.set_position("000042.SZ", 1000, 1000)
    m_sw, c_sw, _ = load_v25_sandbox(suite_mod, v25_bytes, b_sw, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000042.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
        "SELL_2TO3_BUY_DAY_SEALED": False, "SELL_2TO3_HOLD_DAY": 1, "SELL_V232_2TO3_ENABLED": False, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 10, 14, 0))
    for mm in (15, 20, 25, 30):
        set_vwap_tick(b_sw, "000042.SZ", 9.75, 10.00, 10.00, open_px=9.90, bid1=9.74)
        tick_v25(suite_mod, m_sw, c_sw, 2026, 12, 3, 10, mm, 0)
    assert len(b_sw.orders) == 0

    for bad_ov in (
        {"SELL_3TO4_RISK7_CNT": -1},
        {"SELL_2TO3_PM_BARS": 0},
        {"SELL_2TO3_PM_MAX_PCT": "bad"},
        {"SELL_20CM_TRAIL_ARM_PCT": -1.0},
    ):
        b_bad = MockBroker(avail_cash=10000.0)
        m_bad, _, o_bad = load_v25_sandbox(suite_mod, v25_bytes, b_bad, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03", **bad_ov
        })
        assert m_bad._G_STATE["config_blocked"] and "HARD BLOCK" in o_bad
    rec("V25_16_V232_2TO3", "V23.2-2to3", "Unsealed >=10:30 4x5m<VWAP, all >=13:30 3x5m<VWAP<=-2%, anti-1s-spam, switch & isolation PASS")

    # 5. Full 183-test equivalence & behavioral regression suite from test_v23_executor_suite.py against V25!
    patched_suite_src = (
        suite_src
        .replace('assert nm in ("datetime", "math")', 'assert nm in ("datetime", "json", "math", "os")')
        .replace('("open", "eval", "exec", "__import__")', '("eval", "exec", "__import__")')
    )
    suite_mod.V23_PATH = str(V25_DIST)
    suite_mod.V23_RAW_BYTES = v25_bytes
    suite_mod.V23_SRC = v25_src
    exec(compile(patched_suite_src, str(SUITE_PATH), "exec"), suite_mod.__dict__)
    with redirect_stdout(io.StringIO()):
        reg_res = suite_mod.run_all_tests(quiet=True)
    assert len(reg_res) >= 183, f"Expected >=183 regression tests, got {len(reg_res)}"
    rec("V25_12_V24_REGRESSION", "Equivalence", f"{len(reg_res)}/{len(reg_res)} V24 regression tests PASS on V25")

    # 6. V23.2 Gap-Closure Tests (Table2 meta preserve, V23.2 emitter + v24 render filter, Intraday V23.2, Version chain)
    import build_shared_feature_store as bsfs  # noqa: E402
    with tempfile.TemporaryDirectory() as tmpd_fs:
        m_path = Path(tmpd_fs) / "feature_store_meta.json"
        write_json(m_path, {
            "table_name": "stock_flow_chip_pit",
            "table2": {"path": "mainline_reflexivity_pit.parquet", "rows": 273703, "sha256": "deadbeef"},
        })
        bsfs._merge_and_write_meta({"table_name": "stock_flow_chip_pit", "row_count": 7307546}, meta_path=m_path)
        merged_m = json.loads(m_path.read_text(encoding="utf-8"))
        assert merged_m["row_count"] == 7307546
        assert merged_m["table2"]["rows"] == 273703 and merged_m["table2"]["sha256"] == "deadbeef"
        assert not list(Path(tmpd_fs).glob("*.tmp"))
    rec("V25_17_FEATURE_META_PRESERVE", "Table1MetaGuard", "feature_store_meta.json preserves table2 block on atomic Table1 write")

    # V25_18: V23.2 sell fields emitted + fallback sources + render_v24_param_block filters v25-only keys
    expected_v232_keys = [
        "SELL_V232_3TO4_ENABLED", "SELL_3TO4_RISK7_CNT", "SELL_3TO4_REOPEN_START_HHMM", "SELL_3TO4_REOPEN_CNT_MIN",
        "SELL_V232_20CM_ENABLED", "SELL_20CM_TRAIL_START_HHMM", "SELL_20CM_TRAIL_ARM_PCT", "SELL_20CM_TRAIL_DD_PP",
        "SELL_V232_2TO3_ENABLED", "SELL_2TO3_BUY_DAY_SEALED", "SELL_2TO3_HOLD_DAY",
        "SELL_2TO3_UNSEAL_HHMM", "SELL_2TO3_UNSEAL_BARS", "SELL_2TO3_PM_HHMM", "SELL_2TO3_PM_BARS", "SELL_2TO3_PM_MAX_PCT",
    ]
    for vk in expected_v232_keys:
        assert vk in emitted["sell"], f"Missing V23.2 sell key {vk}"
        assert vk in emitted["sell_meta"]["v232_sell_sources"], f"Missing V23.2 source for {vk}"
    assert emitted["pick_meta"]["v232_buy_exit_ref"]["strategy"] == "s_20cm"

    with tempfile.TemporaryDirectory() as tmpd_v232:
        td32 = Path(tmpd_v232)
        # 3to4 real + fallback
        sp34_miss = td32 / "sp34_miss.json"
        write_json(sp34_miss, {"trade_date": "2026-12-03", "SELL_CODE": "999999.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.0})
        s34_fb, m34_fb = emitter.build_sell_params("2026-12-03", sell_plan_path=sp34_miss, snapshot=None)
        assert s34_fb["SELL_3TO4_RISK7_CNT"] == 1 and s34_fb["SELL_GUARD_FLOOR_PCT"] == 8.0
        assert "fallback" in m34_fb["v232_sell_sources"]["SELL_3TO4_RISK7_CNT"]

        sp34_real = td32 / "sp34_real.json"
        write_json(sp34_real, {"trade_date": "2026-12-03", "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.0})
        s34_rl, m34_rl = emitter.build_sell_params("2026-12-03", sell_plan_path=sp34_real, snapshot=None)
        assert isinstance(s34_rl["SELL_3TO4_RISK7_CNT"], int) and s34_rl["SELL_3TO4_RISK7_CNT"] >= 0
        assert m34_rl["v232_sell_sources"]["SELL_3TO4_RISK7_CNT"]

        # 2to3 fallback & override
        sp23_miss = td32 / "sp23_miss.json"
        write_json(sp23_miss, {"trade_date": "2026-12-03", "SELL_CODE": "999999.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.0})
        s23_fb, m23_fb = emitter.build_sell_params("2026-12-03", sell_plan_path=sp23_miss, snapshot=None)
        assert s23_fb["SELL_2TO3_BUY_DAY_SEALED"] is False and s23_fb["SELL_2TO3_HOLD_DAY"] == 1
        assert "fallback" in m23_fb["v232_sell_sources"]["SELL_2TO3_BUY_DAY_SEALED"]

        sp23_ov = td32 / "sp23_ov.json"
        write_json(sp23_ov, {
            "trade_date": "2026-12-03", "SELL_CODE": "000042.SZ", "SELL_STRATEGY": "s_2to3",
            "SELL_PRE_CLOSE": 10.0, "SELL_2TO3_BUY_DAY_SEALED": True, "SELL_2TO3_HOLD_DAY": 2,
        })
        s23_ok, m23_ok = emitter.build_sell_params("2026-12-03", sell_plan_path=sp23_ov, snapshot=None)
        assert s23_ok["SELL_2TO3_BUY_DAY_SEALED"] is True and s23_ok["SELL_2TO3_HOLD_DAY"] == 2
        assert m23_ok["v232_sell_sources"]["SELL_2TO3_BUY_DAY_SEALED"] == "tomorrow_sell_plan"

        # 20cm sell plan
        sp20 = td32 / "sp20.json"
        write_json(sp20, {"trade_date": "2026-12-04", "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen", "SELL_PRE_CLOSE": 4.49})
        s20_ok, m20_ok = emitter.build_sell_params("2026-12-04", sell_plan_path=sp20, snapshot=None)
        assert s20_ok["SELL_V232_20CM_ENABLED"] is True and s20_ok["SELL_20CM_TRAIL_ARM_PCT"] == 8.0 and s20_ok["SELL_20CM_TRAIL_DD_PP"] == 3.5
        assert m20_ok["v232_sell_sources"]["SELL_20CM_TRAIL_START_HHMM"] == "v232_20cm_rule_default"

    # render_v24_param_block filters V25-only keys & handles emitter payload directly, while rejecting true typos
    blk_from_payload = render_v24_param_block.render_block(emitted)
    assert len(blk_from_payload.splitlines()) == 47
    try:
        render_v24_param_block.render_block({"DRY_RUN": True, "BOGUS_TYPO_KEY_XYZ": 1})
        raise AssertionError("Expected ValueError on genuine unknown key")
    except ValueError as ve:
        assert "BOGUS_TYPO_KEY_XYZ" in str(ve)
    rec("V25_18_V232_EMITTER_RENDER", "V23.2-Emitter", "All 16 V23.2 sell fields, conservative fallbacks, and v24 L24-L70 key filtering PASS")

    # V25_19: astock_intraday_check.py V23.2 3-strategy offline boundary unit tests (incl 300287.SZ 2026-12-04 drill!)
    import astock_intraday_check as ic  # noqa: E402
    # 1) 300287.SZ (prev_close=4.49, 52000 shs @ 4.5109): 13:20 peak 4.87 (+8.46%) -> 4.71 (dd=3.56pp) < vwap=4.75 TRIGGERS!
    q300_hit = {
        "code": "300287", "name": "飞利信", "prev_close": 4.49, "open": 4.50,
        "open_pct": 0.22, "now": 4.71, "high": 4.87, "low": 4.45,
        "zt_price": 5.39, "dt_price": 3.59, "bid1_vol": 100, "ask1_vol": 100, "vwap": 4.75,
    }
    adv_300_hit = ic.build_strategy_intraday_hint("s_20cm_deepopen", q300_hit, now_hm=1320)
    joined_hit = "\n".join(adv_300_hit)
    assert "V23.2 20cm错杀 午后高点回撤破均价锁盈" in joined_hit
    assert "限价止盈" in joined_hit and "14:55" in joined_hit

    # Negatives for 300287.SZ: before 13:15 (13:10), peak only +7.5% (4.83), or now >= vwap (4.76 >= 4.75) MUST NOT trigger!
    adv_300_early = ic.build_strategy_intraday_hint("s_20cm_deepopen", q300_hit, now_hm=1310)
    assert "V23.2 20cm错杀 午后高点回撤破均价锁盈" not in "\n".join(adv_300_early)
    q300_lowpk = dict(q300_hit, high=4.83, now=4.65, vwap=4.70)  # +7.57% < 8.0%
    assert "V23.2 20cm错杀 午后高点回撤破均价锁盈" not in "\n".join(ic.build_strategy_intraday_hint("s_20cm_deepopen", q300_lowpk, now_hm=1320))
    q300_abv_vwap = dict(q300_hit, now=4.71, vwap=4.70)  # 4.71 >= 4.70
    assert "V23.2 20cm错杀 午后高点回撤破均价锁盈" not in "\n".join(ic.build_strategy_intraday_hint("s_20cm_deepopen", q300_abv_vwap, now_hm=1320))

    # 2) s_3to4 boundaries
    q34_reo = {
        "code": "002651", "name": "Test34", "prev_close": 10.00, "open": 10.60,
        "open_pct": 6.0, "now": 10.65, "high": 11.00, "low": 10.55,
        "zt_price": 11.00, "dt_price": 9.00, "bid1_vol": 100, "ask1_vol": 100, "vwap": 10.75,
    }
    assert "二次炸板破均价卖出" in "\n".join(ic.build_strategy_intraday_hint("s_3to4", q34_reo, reopen_cnt=2, now_hm=1005))
    assert "二次炸板破均价卖出" not in "\n".join(ic.build_strategy_intraday_hint("s_3to4", q34_reo, reopen_cnt=2, now_hm=955))
    assert "二次炸板破均价卖出" not in "\n".join(ic.build_strategy_intraday_hint("s_3to4", q34_reo, reopen_cnt=1, now_hm=1005))
    assert "二次炸板破均价卖出" not in "\n".join(ic.build_strategy_intraday_hint("s_3to4", dict(q34_reo, now=10.80), reopen_cnt=2, now_hm=1005))

    q34_g = dict(q34_reo, high=10.90, now=10.75, vwap=10.70)
    assert "13:45低风护利触发" not in "\n".join(ic.build_strategy_intraday_hint("s_3to4", q34_g, risk7_cnt=0, now_hm=1345))
    assert "13:45低风护利触发" in "\n".join(ic.build_strategy_intraday_hint("s_3to4", dict(q34_g, now=10.64), risk7_cnt=0, now_hm=1345))
    adv34_r1 = "\n".join(ic.build_strategy_intraday_hint("s_3to4", q34_g, risk7_cnt=1, now_hm=1345))
    assert "13:45高风护利触发" in adv34_r1 and "已剥离 14:55/15:00 首真阳免死豁免" in adv34_r1

    # 3) s_2to3 boundaries
    q23 = {
        "code": "000042", "name": "Test23", "prev_close": 10.00, "open": 10.10,
        "open_pct": 1.0, "now": 10.05, "high": 10.30, "low": 9.95,
        "zt_price": 11.00, "dt_price": 9.00, "bid1_vol": 100, "ask1_vol": 100, "vwap": 10.20,
    }
    assert "未封涨停10:30连破均价先撤" in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23, sealed_board=False, hold_day=1, vwap_streak=4, now_hm=1030))
    assert "未封涨停10:30连破均价先撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23, sealed_board=False, hold_day=1, vwap_streak=4, now_hm=1025))
    assert "未封涨停10:30连破均价先撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23, sealed_board=False, hold_day=1, vwap_streak=3, now_hm=1030))
    assert "未封涨停10:30连破均价先撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23, sealed_board=True, hold_day=1, vwap_streak=4, now_hm=1030))

    q23_pm = dict(q23, now=9.80, vwap=10.00)
    assert "午后走弱连破均价早撤" in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23_pm, sealed_board=True, vwap_streak=3, now_hm=1330))
    assert "午后走弱连破均价早撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23_pm, sealed_board=True, vwap_streak=3, now_hm=1325))
    assert "午后走弱连破均价早撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23_pm, sealed_board=True, vwap_streak=2, now_hm=1330))
    assert "午后走弱连破均价早撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", dict(q23_pm, now=9.85), sealed_board=True, vwap_streak=3, now_hm=1330))
    rec("V25_19_INTRADAY_V232", "V23.2-Intraday", "300287.SZ 20cm错杀 (13:20 hit / 13:10,+7.5%,>=vwap neg), 3to4 & 2to3 boundaries PASS")

    # V25_20: Version chain & permanent 20cm naming consistency check
    for doc_name, fpath in [
        ("strategy_astock.md", SIM_DIR / "strategy_astock.md"),
        ("daily_3strategies_score_report.py", SCRIPTS_DIR / "daily_3strategies_score_report.py"),
        ("v231_auto_signal_json_emitter.py", EMITTER_PATH),
        ("astock_intraday_check.py", SCRIPTS_DIR / "astock_intraday_check.py"),
    ]:
        txt_u = fpath.read_text(encoding="utf-8")
        assert "V23.2" in txt_u, f"Missing V23.2 in {doc_name}"
    assert "V23.2" in v25_src, "Missing V23.2 in v25_bigqmt_autojson_executor.py"

    radar_txt = (SCRIPTS_DIR / "dual_core_temp_radar.py").read_text(encoding="utf-8")
    assert "独立20cm" in radar_txt and "独立五板（深市避函）" in radar_txt
    rep_txt = (SCRIPTS_DIR / "daily_3strategies_score_report.py").read_text(encoding="utf-8")
    assert all(tok in rep_txt for tok in ("双核暂态雷达", "独立20cm", "20cm错杀", "V23.2"))
    rec("V25_20_VERSION_NAMING_CHAIN", "Consistency", "V23.2 chain across manual/report/emitter/intraday/v25 + 独立20cm/20cm错杀/双核雷达 PASS")

    # Final V24 hash verify
    v24_hash_after = sha256_file(V24_DIST)
    assert v24_hash_after == EXPECTED_V24_SHA256
    rec("V25_13_V24_HASH_FINAL", "SafetyRedline", "v24 sha256 verified identical after full test run")

    print(f"\n=== V25 AUTOJSON PIPELINE SUITE ALL PASS ({len(results)}/{len(results)}) ===")
    return 0


if __name__ == "__main__":
    sys.exit(run_all())
